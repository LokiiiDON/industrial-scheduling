import time
import math
import pandas as pd
from data_generation import data_gen
from operator import add, sub, mul, itemgetter#运算符，加减乘，最后一个是，比如temgetter(2)(r)，取列表r的第三项


# Helper functions (behavior preserved)
def div(a, b):#被除数不能为0
    """Safe division used inside evolved rules: returns 1 on division by zero."""
    try:
        return a / b
    except ZeroDivisionError:
        return 1


def IF_3(a, b, c):
    """Ternary helper used inside evolved rules.
   
    if a >= 0:
    return b
else:
    return c
       
    """
    return b if a >= 0 else c


# Precompute per-job arrays to make priority evaluation O(1)
def _precompute_job_views(instance):#提前计算每个 Job 的关键统计量，避免调度重复计算，
    """
    jobs = instance[0]
    ops  = instance[1]
    Build constant-time views for each job:

    Returns:
      pts[j] : list of processing times for job j (per operation).对于job j,他每一个的operation的p
      sro[j] : suffix sums（work remaining）;Job j 从第 k 个 operation 开始，到结束，还剩多少 processing time。
      sro[j][k] = sum of op times from k..end (work remaining from op k).就是k下标之后的p累加
      npt[j] : next processing time; npt[j][k] = time of op k+1 (0 on last op).k下标的下一个标的operation运行时间
     """
    #pj=[9,25,4]
    #_>npt=[25,4,0]工序0，1，2分别的下一个工序所对应的顺序，因为这里的0-3是某一个job内部的顺序
    
    """
    因为之前安排调度都要重新遍历operation，所以现在直接查表sro[j][k]
    These replace inner loops inside rule evaluation (WR, SL, CR, Npt, etc.)WR:当前k-end的operationd的剩余工作时间；SL：slack,宽松时间=due day-current time-WR;CR = Critical Ratio紧急率，见图
    """
    jobs = instance[0]  # jobs list
    ops = instance[1]  # operations list

    pts, sro, npt = {}, {}, {}#字典

    for j, job in enumerate(jobs):#遍历jobs,并获取job编号
        start = job[3]  # index of job j's first operation in ops，3对应之前generation 文件的job structure first_loc
        n_ops = job[2]  # number of operations in job j，当前job有多少道operation

        # Per-op processing times for this job
        pj = [ops[start + k][3] for k in range(n_ops)]#当前 Job 的第 k 个 operation的所有p（从头到尾）
        pts[j] = pj

        # Suffix sums (work remaining from op k)
        s = [0] * n_ops
        run = 0
        for k in range(n_ops - 1, -1, -1):#从最后一个opration往前遍历
            run += pj[k]
            s[k] = run
        sro[j] = s

        # Next processing time per op (0 for last op)
        nj = [0] * n_ops
        for k in range(n_ops - 1):#最后一个工序开始遍历
            nj[k] = pj[k + 1]
        npt[j] = nj

    return pts, sro, npt


# Main simulator (event-driven; identical scheduling decisions as original)开始模拟的核心
def simulate(rule, instance, no_jobs, no_warm):#dispatching rule, 车间数据，job数量，不计入统计结果的数据，让系统先热身warm-up jobs
    """
    Run a non-delay JSSP simulation using a priority 'rule' (string expression).
    """
    rule_str = str(rule)#转字符串
    compiled_rule = compile(rule_str, "<string>", "eval")#又转换成可以计算的对象

    # Detect which symbols the rule actually uses (keeps behavior identical)就是遍历当前rule，检查有没有动态的特征，一开始特征默认静态，后面一旦检查到有符合动态特征的，就修改现在rule状态
    present_terms = []#存当前 rule 里出现过的特征名
    dynamic = False#默认认为 rule 不是动态的
    for ter_id in ["JR", "OR", "RO", "WR", "PT", "DD", "CT", "SL", "WT", "Npt", "WINQ", "Apr",
                   "JW", "FDD", "CR", "AVPRO", "MOD", "NSL", "ATC", "COVERT", "OPFSLK", "WSL"]:
        if ter_id in rule_str:#检查当前rule有没有用到这个特征
            present_terms.append(ter_id)
            # These terms depend on time/queues ⇒ recompute for dynamic rules
            if ter_id in ["Apr", "CT", "WINQ", "WT", "SL", "CR", "ATC", "MOD", "NSL", "COVERT", "OPFSLK", "WSL"]:
                dynamic = True#存在这些特征默认rule是动态的

    # Precomputed views per job (work remaining, next-pt, etc.)
    pts, sro, npt = _precompute_job_views(instance)#提前计算每个 Job 的关键统计量，避免调度重复计算

    mach_finishes = {}  # {machine_id: finish_time}#machine完成时间表

    # Initialization: seed first batch of jobs that share the earliest release
    sim_time, no_finish = 0, 0
    first_time = instance[0][0][1]#job list,第0个job，release date

    # Gather machines for the very first operation of all jobs released at first_time
    first_opr_machines = []#存第一批job的首工序所需machine,下标是job名称
    dict_first_opr_machines = {}#machine → competing jobs
    """
   first_opr_machines = [2,1,2,0] 
    {
 2:[0,2],
 1:[1],
 0:[3]
}
    意思是对于M2，存在job0和job2竞争。。。
    """
    job_idx_scan = 0#从第一个job开始检查。
    while job_idx_scan < no_jobs and instance[0][job_idx_scan][1] == first_time:#只处理最早时间的job，就是扫描到的job的释放时间比第一个job的释放时间
        first_opr_loc = instance[0][job_idx_scan][3]#当前job的第一个operation在整个job的operation的位置
        first_opr_machines.append(instance[1][first_opr_loc][2])#opration structure,上边，machine id
        job_idx_scan += 1

    # Map machine → list of job indices competing for that machine at first_time
    for idx, m in enumerate(first_opr_machines):#idx这里是jon在first_batch里面的编号
        dict_first_opr_machines.setdefault(m, []).append(idx)#machine m增加一个竞争job
    """
    
    {
 2:[0],
 1:[1]
}
 |   
    
 {
 2:[0,2],
 1:[1]
}   
    
    现在job0和2都在竞争m2
    
    
    """

    sim_time = first_time#当前时间，也就是第一批job到达的顺序变为仿真开始时间
    no_release = len(first_opr_machines)  # how many jobs have been released so far已经到达的job数量=现在第一批释放的job的数量长度
#--------------------------------------------------------------------------------------------------------------------------------------------
    # Build the rule evaluation namespace for a single operation quickly.
    # Only terms referenced by the rule are populated.
    def build_namespace(base_ns, job_idx, opr_idx, opr_loc, opr_row, comp_ops=None, mqueue=None):#一个变量字典。
        ns = base_ns  # mutate local dict to avoid allocations#基础字典，后面不断更新
        jobs = instance[0]

        # Static job/operation attributes (added only if used by the rule)#ns是namespace
        if "JR" in present_terms:  ns["JR"] = jobs[job_idx][1]#Job Release time
        if "OR" in present_terms:  ns["OR"] = opr_row[5]#Operation Release time
        if "DD" in present_terms:  ns["DD"] = jobs[job_idx][6]#due date
        if "JW" in rule_str:       ns["JW"] = jobs[job_idx][5]  # keep original string check,job weight
        if "RO" in present_terms:  ns["RO"] = jobs[job_idx][2] - opr_idx#Remaining Operations
        if "PT" in present_terms:  ns["PT"] = opr_row[3]#processing time of current operation
        if "CT" in present_terms:  ns["CT"] = sim_time#Current Time
        if "WT" in present_terms:  ns["WT"] = sim_time - opr_row[5]#Waiting Time
        if "Npt" in present_terms: ns["Npt"] = npt[job_idx][opr_idx] if (opr_idx + 1) <= jobs[job_idx][2] else 0#下一工序processing time?
        if "WR" in present_terms:  ns["WR"] = sro[job_idx][opr_idx]#Work Remaining
        if "SL" in present_terms:  ns["SL"] = jobs[job_idx][6] - sim_time - sro[job_idx][opr_idx]#距离due date还剩多少余量。见图
        if "NSL" in present_terms: ns["NSL"] = min(jobs[job_idx][6] - sim_time - sro[job_idx][opr_idx], 0)#SL<0，来不及
# 以下是动态
        # Averages over competing ops or machine queues计算平均加工时间
        if "Apr" in present_terms:
            if comp_ops:#当前正在竞争machine的operations
                ns["Apr"] = sum(o[3] for o in comp_ops) / len(comp_ops)#o:operation structure,这里[3] processing_time,算式意思是当前竞争operation的加工时间和除以长度=平均加工时间
            elif mqueue:
                ns["Apr"] = sum(o[3] for o in mqueue) / len(mqueue)#没有operation，用machine队列
            else:
                ns["Apr"] = 0

        # Average waiting in next queue (if next machine exists and has a queue)
        if "WINQ" in present_terms:#WINQ：Work In Next Queue
            next_m = instance[1][opr_loc + 1][2] if (opr_idx + 1) < jobs[job_idx][2] else 100#下一工序需要的machine定义为next_m;某job的下一道工序小于当前运行job的operation总数，即判断是否当前job到了最后一道工序，防止越界
            if next_m != 100 and instance[2][next_m].queue:#如果存在下一machine
                q = instance[2][next_m].queue#这台machine当前等待队列
                ns["WINQ"] = sum(o[3] for o in q) / len(q)#下一machine queue中的平均processing time
            else:
                ns["WINQ"] = 0

        if "FDD" in present_terms: ns["FDD"] = jobs[job_idx][1] + jobs[job_idx][4]#FDD=该job的释放时间+该job下面所有operation的总体加工时间
        if "CR" in present_terms:
            denom = sro[job_idx][opr_idx]#从当前operation开始，当前job剩余的总加工时间
            ns["CR"] = (jobs[job_idx][6] - sim_time) / denom if denom != 0 else 1#(due-当前仿真时间)/剩余加工时间=CR,当前时间压力，见图
        if "AVPRO" in present_terms: ns["AVPRO"] = jobs[job_idx][4] / jobs[job_idx][2]#平均每道工序加工时间
        if "MOD" in present_terms: ns["MOD"] = max(jobs[job_idx][6], sim_time + sro[job_idx][opr_idx])#在due和当前仿真时间+剩余工作量中间选个最大的，即最快可能完成时间
        if "OPFSLK" in present_terms: ns["OPFSLK"] = max(sim_time + opr_row[3] - opr_row[5] - jobs[job_idx][4], 0)#当前operation还剩多少时间余量。即slack最小为01，OPFSLK 是 operation-level slack

        # WSL requires WINQ over relevant set and remaining work
        if "WSL" in present_terms:
            SRO = sro[job_idx][opr_idx]#从当前operation开始，当前job剩余的总加工时间
            next_m = instance[1][opr_loc + 1][2] if (opr_idx + 1) < jobs[job_idx][2] else 100##下一工序需要的machine定义为next_m;某job的下一道工序小于当前运行job的operation总数，即判断是否当前job到了最后一道工序，防止越界
            if next_m != 100 and comp_ops:
                WINQ = sum(o[3] for o in comp_ops) / len(comp_ops)
            elif next_m != 100 and mqueue:
                WINQ = sum(o[3] for o in mqueue) / len(mqueue)
            else:
                WINQ = 0
            ns["WSL"] = min(jobs[job_idx][6] - sim_time - WINQ - SRO, 0)#due-仿真开始时间-下一队列的平均加工时间-剩余工作量；WSL：下一machine queue拥堵程度。

        # ATC uses weight, processing time, due date, average PT, and remaining work；Apparent Tardiness Cost优先权重大，快迟到，加工时间短
        if "ATC" in present_terms:
            W = jobs[job_idx][5]#job 权重
            PT = opr_row[3]#当前operation加工时间
            DD = jobs[job_idx][6]#due
            if comp_ops:
                Apr = sum(o[3] for o in comp_ops) / len(comp_ops)#当前竞争queue平均processing time。
            elif mqueue:
                Apr = sum(o[3] for o in mqueue) / len(mqueue)#没有operation，用machine队列
            else:
                Apr = 0
            b, k = 2, 3#??due-date pressure敏感度??
            SRO3 = 3 * sro[job_idx][opr_idx]  # matches original scaling
            denom = (k * Apr) if Apr != 0 else float('inf')#缩放？？
            arg = (DD - SRO3 - sim_time - PT) / denom if denom != float('inf') else float('inf')#slack
            ns["ATC"] = - (W / PT) * math.exp(-max(arg, 0))#值越小优先级越高

        # COVERT priority#经典 dispatching heuristic,越快迟到，加工时间越短，优先级越高
        if "COVERT" in present_terms:
            DD = jobs[job_idx][6]
            PT = opr_row[3]
            SPT = jobs[job_idx][4]#当前job total processing time。
            b, k = 2, 2
            rem = max(DD - sim_time - sro[job_idx][opr_idx], 0)#slack
            denom = (k * b * SPT) if (k * b * SPT) != 0 else float('inf')#平滑slack影响
            val = 1 - (rem / denom if denom != float('inf') else 0)
            ns["COVERT"] = - (1 / PT) * max(val, 0)##值越小优先级越高

        return ns

    # Seed machines at first_time: either start immediately or resolve ties by rule#DES正式调度
    for mach, idxs in dict_first_opr_machines.items():#dict_first_opr_machines:machine → competing jobs
        if len(idxs) == 1:#只有一个job竞争machine
            j0 = idxs[0]
            opr = instance[1][instance[0][j0][3]]#在operation structure下，找这个job的第一道operation
            instance[2][opr[2]].curr_opr = opr#machine当前正在加工这个operation
            mach_finishes[opr[2]] = sim_time + opr[3]#当前operation在machine的完工时间
        else:
            # Competing ops for the same machine => compute rule priority and pick smallest value#多个job竞争machine时
            comp_operations = [instance[1][instance[0][job_i][3]] for job_i in idxs]#当前竞争machine的所有operations。
            for opr in comp_operations:
                j, oi, ol = opr[0], opr[1], opr[4]
                ns = {"add": add, "sub": sub, "mul": mul, "div": div, "abs": abs, "min": min, "max": max, "IF_3": IF_3}
                ns = build_namespace(ns, j, oi, ol, opr, comp_ops=comp_operations, mqueue=None)#真正开始计算调度特征
                opr[-1] = eval(compiled_rule, ns)#operation priority value
            comp_operations.sort(key=itemgetter(-1))#按priority value排序，从小到大，根据前面计算出的调度特征
            opr = comp_operations.pop(0)  # lowest value = highest priority
            instance[2][opr[2]].curr_opr = opr#machine当前正在加工这个operation
            mach_finishes[opr[2]] = sim_time + opr[3]#当前operation在machine的完工时间
            for rem in comp_operations:#remaining operation
                instance[2][rem[2]].queue.append(rem)#没选中的operation进入machine queue等待。

    # Event-driven loop: jump to next release/finish time on each iteration
    while no_finish < no_jobs:#只要还有job没有完成
        # Next pending release and next machine finish
        next_release_time = instance[0][no_release][1] if no_release < no_jobs else math.inf#下一个job的释放时间
        next_finish_time = min(mach_finishes.values(), default=math.inf)#所有正在工作的machine中，最早完成加工的时间。
        sim_time = min(next_release_time, next_finish_time)#当前系统只有两种可能，要么下一批job释放，要么这一批job做完，所以谁先发生先处理谁

        # 1) Handle RELEASES at sim_time (same order as original)
        while no_release < no_jobs and instance[0][no_release][1] == sim_time:#当前时刻有哪些job release
            opr = instance[1][instance[0][no_release][3]]#找到当前release job的第一道operation
            m = opr[2]
            if instance[2][m].curr_opr != "Idle":#当前machine正在忙
                instance[2][m].queue.append(opr)#进入等待队列
            else:
                instance[2][m].curr_opr = opr#当前machine空闲
                mach_finishes[m] = sim_time + opr[3]#更新加工完成时间
            no_release += 1#已经释放job数量+1

        # 2) Handle FINISHES at sim_time
        if mach_finishes:
            earliest = min(mach_finishes.values())#找最早完成加工的machine时间。
            if earliest == sim_time:#当前时间是不是finish event时刻。
                # All machines that finish now (preserve set comprehension behavior)
                min_keys = [k for k, v in mach_finishes.items() if v == earliest]#所有同时完成的machine
                for fin_mac_idx in min_keys:#逐个处理这些完成加工的machine。fin_mac_idx：完成加工的machine编号
                    opr = instance[2][fin_mac_idx].curr_opr#取出当前这台machine正在加工的operation

                    # Push the *next* operation of this job (if any) to its machine or start it if idle
                    if opr[1] < instance[0][opr[0]][2] - 1:#判断当前operation是不是最后一道工序
                        instance[1][opr[4] + 1][5] = sim_time  # set arrival to machine，下一operation在当前时刻到达machine
                        next_opr = instance[1][opr[4] + 1]#取job下一道工序
                        m2 = next_opr[2]#下一operation需要哪台machine。
                        if instance[2][m2].curr_opr != "Idle":#看下个machine忙不忙
                            instance[2][m2].queue.append(next_opr)#忙就进队列排队
                        else:
                            instance[2][m2].curr_opr = next_opr#machine立刻开始加工下一operation，就是下一operation就变成当前operation
                            mach_finishes[m2] = sim_time + next_opr[3]#更新machine完成时间。
                    else:
                        # Job finished: record completion time and bump counter
                        instance[0][opr[0]][7] = sim_time#当前operation已经是最后一道工序,到达最终时刻
                        no_finish += 1#完成job数量加1
                    """
                    当前operation结束
                        ↓
                检查job是否还有下一工序
                         ↓
                       有：
                 去下一machine
                       无：
                    job结束
                    
                    
                    """

                    # Machine becomes free → choose next from its queue by rule
                    q = instance[2][fin_mac_idx].queue#取当前machine的等待队列,和前面一样的
                    if q:
                        if not dynamic:
                            # Static rule: compute once per operation if not already set
                            for wait_opr in q:#遍历queue里的所有waiting operations。
                                if wait_opr[-1] == "No priority":#如果之前这个operation还没有计算过priority
                                    j, oi, ol = wait_opr[0], wait_opr[1], wait_opr[4]
                                    ns = {"add": add, "sub": sub, "mul": mul, "div": div, "abs": abs, "min": min,
                                          "max": max, "IF_3": IF_3}#创建rule evaluation namespace，即eval运行环境
                                    ns = build_namespace(ns, j, oi, ol, wait_opr, comp_ops=None, mqueue=None)#真正开始计算特征
                                    wait_opr[-1] = eval(compiled_rule, ns)#计算operation priority score，之后的代码会根据这个score来排序
                        else:
                            # Dynamic rule: recompute priority for all waiting ops each time重新计算queue里所有operation的priority
                            for wait_opr in q:
                                j, oi, ol = wait_opr[0], wait_opr[1], wait_opr[4]
                                ns = {"add": add, "sub": sub, "mul": mul, "div": div, "abs": abs, "min": min,
                                      "max": max, "IF_3": IF_3}#rule evaluation namespace。
                                ns = build_namespace(ns, j, oi, ol, wait_opr, comp_ops=None, mqueue=q)#与静态的区别在这里，因为这里的rule有动态特征，比如WINGQ
                                wait_opr[-1] = eval(compiled_rule, ns)

                        # Select operation with smallest priority value
                        q.sort(key=itemgetter(-1))#排序，priority值越小，优先级越高
                        nxt = q.pop(0)#取queue第一个operation
                        instance[2][fin_mac_idx].curr_opr = nxt#machine开始加工这个operation
                        mach_finishes[fin_mac_idx] = sim_time + nxt[3]#完成时间更新
                    else:
                        # No waiting operations: machine goes idle
                        instance[2][fin_mac_idx].curr_opr = "Idle"#等待队列为空
                        del mach_finishes[fin_mac_idx]#删除finish记录

    # KPI computation仿真结束后计算KPI指标。
    # makespan = sim_time - 1

    # Job_flow_time = [completion_time_for_the_last_operation_of_this_job - job_release_date]#该job在系统里的“总逗留时间”
    mean_flow_time = sum([job[7] - job[1] for job in instance[0]]) / len(instance[0])

    # Job_tardiness = [completion_time_for_the_last_operation_of_this_job - job_due_date]
    # tardiness = [(job[7] - job[6])
    #              for job in instance[0][no_warm:]
    #              if (job[7] - job[6]) > 0]
    #
    # total_weighted_tardiness = sum([max(job[7] - job[6], 0) * job[5]
    #                                 for job in instance[0][no_warm:]
    #                                 if max(job[7] - job[6], 0) > 0])
    #
    # max_flow_time = max([job[7] - job[1] for job in Instance[0][no_warm:]])
    #
    # no_tardy = len(tardiness)
    #
    # if len(tardiness) == 0.0:
    #     mean_tardiness = 0.0
    # else:
    #     mean_tardiness = sum(tardiness) / (no_jobs - no_warm)
    # Reset priorities to original sentinel value for reuse
    for opr in instance[1]:
        opr[-1] = "No priority"#重置所有operation priority
    return round(mean_flow_time, 2),#平均flow time

#------------------------------------------------------------------------------------------------------------------
# Batch runner: builds instances and writes mean tardiness per rule to Excel主程序开始
if __name__ == '__main__':
    # Problem configuration
    no_opr = 7
    no_mach = 25
    min_pro, max_pro = 10, 20#the range of P
    no_j, warm_j = 3000, 600#前600个job不计入统计

    # Instance difficulty
    tight = [2.5]#越小，due date越紧张
    utilization = [0.81]

    # LLM rules，priority function
    rules = [
        "ATC",
        "PT+WINQ",
        "ATC + WINQ + (PT * 1.5 / JW) + SL / WR + PT",
        "ATC + WINQ + (PT * 1.5 / JW) + (PT + SL - (CT - OR)) / WR",
        "(SL * 2) / WR + PT * 2 + WINQ",
        "ATC + (PT + WINQ) / JW + NSL * JW / WR",
        "ATC + PT / JW + (SL - WINQ) / WR * JW",
        "ATC + (PT + WINQ) / JW + SL / WR * JW",
        "ATC + PT / JW + SL / WR * JW",
    ]

    seeds = [565, 637, 126, 625, 437, 7052, 7503, 3317, 6122, 8059, 7522, 6224, 2320, 8500, 3131, 1364, 5887, 145, 405,
             368]

    start = time.time()
    # Write all configurations to a single workbook (one sheet per (tight, util))
    with pd.ExcelWriter(r"C:\Users\gr0826ek\OneDrive - 学校法人立命館\Desktop\JSSP\LLM_rules_case_2.xlsx", engine='xlsxwriter') as writer:
        for t in tight:
            for u in utilization:
                print(t, u)
                rep_result = {}
                for rep_idx, seed in enumerate(seeds):
                    # Generate problem instance for this seed/config
                    instance = data_gen(seed, no_j, no_opr, no_mach, min_pro, max_pro, t, u)

                    # Evaluate all rules on the same instance
                    key = f"{rep_idx}"
                    rep_result[key] = []
                    for r in rules:
                        rep_result[key].append(simulate(r, instance, no_j, warm_j)[0])
                    print(rep_result[key])

                # Save mean tardiness per rule across replications in a dedicated sheet
                pd.DataFrame(rep_result).to_excel(writer, sheet_name=f'config({t}, {u})')
                print("elapsed sec:", round(time.time() - start, 2))
"""
| 特征 | 含义             |
| -- | -------------- |
| PT | 当前工序加工时间       |
| WR | 剩余总工作量         |
| DD | due date       |
| WT | waiting time   |
| SL | slack          |
| CR | critical ratio |











instance =
(
 jobs_list,        # [0]#就是job structure
 operations_list,  # [1]
 mach_list         # [2]
)
"""