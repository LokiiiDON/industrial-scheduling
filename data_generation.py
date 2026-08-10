import random
import math
import numpy as np
import itertools


def data_gen(seed_value, no_jobs, no_operations, no_machines,
                 min_process, max_process, tightness_factor, utilization):
    """
    Generate a synthetic Job Shop Scheduling instance.

    Each job consists of a sequence of operations. Operations are assigned to
    machines in a way that avoids consecutive duplicates, and their processing
    times are sampled randomly. Job due dates are based on release dates and a
    tightness factor.

    Parameters
    ----------
    seed_value : int
        Random seed for reproducibility.
    no_jobs : int
        Number of jobs to generate.
    no_operations : int
        Number of operations per job.
    no_machines : int
        Number of machines in the system.
    min_process : int
        Minimum processing time for an operation.最小加工时间
    max_process : int
        Maximum processing time for an operation.最大加工时间，最大最小加工时间随机采样
    tightness_factor : float
        Factor that controls job due dates (higher = looser deadlines).due_date =release_date +tightness_factor * total_processing_time
    utilization : float
        Target utilization level, affects job release dates.控制工厂忙碌程度=所有到达的工作/容量

    Returns
    -------
    jobs_list : list of lists
        Each job represented as:
        [job_id, release_date, no_operations, first_op_index,
         total_proc_time, job_weight, due_date, completion_placeholder]
    operations_list : list of lists
        Each operation represented as:
        [job_id, op_id, machine_id, proc_time,
         global_op_index, op_release_date, priority_placeholder]
    mach_list : list of Machine
        List of machine objects, all initialized to Idle.
    """


    # -----------------------------
    # Reproducibility
    # -----------------------------
    random.seed(seed_value)
    np.random.seed(seed_value)

    # -----------------------------
    # Precompute constants
    # -----------------------------
    avg_proc_time = (min_process + max_process) / 2 #平均加工时间
    mean_interarrival = (avg_proc_time * no_operations) / (utilization * no_machines)#平均多久来一个新job:(avg_proc_time * no_operations)=一个job总工作量；
    exp_rate = 1.0 / mean_interarrival  # parameter for exponential distribution

    # -----------------------------
    # Job weights distribution
    # 20% chance of weight=4, 60% weight=2, 20% weight=1
    # -----------------------------
    job_weights = random.choices([4, 2, 1], weights=[20, 60, 20], k=no_jobs)#job的高，中，低 优先级

    jobs_list, operations_list = [], []#空列表
    first_loc = 0     # index of the first operation of current job
    opr_loc = 0       # global operation counter across all jobs

    # -----------------------------
    # Initial release date
    # -----------------------------
    release_date = math.ceil(random.expovariate(exp_rate))

    # -----------------------------
    # Generate each job
    # -----------------------------
    for job in range(no_jobs):

        # --- Machine sequence (no consecutive duplicates)
        # Take a random permutation of machines and cycle it随机顺序，无线循环
        perm = list(range(no_machines))
        random.shuffle(perm)#shuffle打乱顺序
        mach_iter = itertools.cycle(perm)#创建无限循环迭代器

        # --- Processing times for this job (vectorized)
        # randint upper bound is exclusive → use max_process+1
        pro_times = np.random.randint(min_process, max_process + 1, size=no_operations)#当前所有工序的p，长度等于工序数量，输出是p=[]
        sum_pro_time = int(pro_times.sum())#计算这个job所有加工时间,上面的加一起

        # --- Create job entry
        jobs_list.append([
            job,                # job_id
            release_date,       # release date
            no_operations,      # number of operations in this job
            first_loc,          # starting index of this job's ops in operations_list
            sum_pro_time,       # total processing time of this job
            job_weights[job],   # job weight
            release_date + int(tightness_factor * sum_pro_time),  # due date
            "None"              # completion time placeholder
        ])

        # --- Generate operations for this job
        for op_idx, pt in enumerate(pro_times):
            machine_id = next(mach_iter)  # pick next machine from cycled permutation
            operations_list.append([
                job,                        # job_id
                op_idx,                     # operation_id，当前job的第几个工序，工序顺序关系
                machine_id,                 # assigned machine
                int(pt),                    # processing time
                opr_loc,                    # global operation index#对于一个job的operation编号，所有 Job 之间共享的 operation 唯一编号
                release_date if op_idx == 0 else 0,  # release date (only for first op)
                "No priority"               # placeholder#还没分配
            ])
            opr_loc += 1

        # Update job start index for next job
        first_loc += no_operations

        # Next job's release date (exponential interarrival)
        release_date += math.ceil(random.expovariate(exp_rate))

    # -----------------------------
    # Machine objects
    # -----------------------------
    mach_list = [Machine() for _ in range(no_machines)]
    return jobs_list, operations_list, mach_list#instance factor


class Machine(object):
    """Simple machine representation with a queue and idle status."""
    def __init__(self):
        self.queue = []#等待队列
        self.curr_opr = "Idle"#当前空闲

#----------------------------------------------------------------------------------------------
if __name__ == '__main__':
    # Example instance: 10 jobs, 20 operations each, 10 machines
    instance = data_gen(100, 10, 20, 10, 1, 49, 4, 0.8)
    """
    (seed_value, no_jobs, no_operations, no_machines,
                 min_process, max_process, tightness_factor, utilization):
 
    """
    # Print first 20 operations for sanity check 安全检查
    for i in range(20):
        print(instance[1][i])#在job1,operation list 中第i个operation

    ops = instance[1][:20]#第一个job的0-19的operation
    print("shape ok ->", all(len(r) == 7 for r in ops))#检查输出的operation是否有7个字段
    print("ids ok ->", [r[1] for r in ops] == list(range(20)))#20个operation编号是否正确，对于一个job下的index，即op_idx
    print("op_loc ok ->", [r[4] for r in ops] == list(range(20)))#因为这里只看第一个job，所以范围也是0-19
    print("times in range ->", all(1 <= r[3] <= 49 for r in ops))#看看p是否属于1-49
    print("no consecutive machines ->", all(ops[i][2] != ops[i + 1][2] for i in range(19)))#避免重复，ops[i][2]是第i个工序在m2上,即下一个operation不在m2
    print("release only first op ->", ops[0][5] > 0 and all(r[5] == 0 for r in ops[1:]))#ops[0][5] > 0，第一个 operation 有 release time，其他的工序没有

"""
 instance（operatio structure）
| 下标 | 含义              |
| -- | --------------- |
| 0  | 属于哪个job         |
| 1  | operation编号     |
| 2  | machine         |
| 3  | processing time |
| 4  | 全局operation id  |
| 5  | release time    |
| 6  | priority        |



job structure

     
       0      job,                # job_id
       1  release_date,       # release date
       2     no_operations,      # number of operations in this job
       3     first_loc,          # starting index of this job's ops in operations_list
       4     sum_pro_time,       # total processing time of this job
       5     job_weights[job],   # job weight
       6     release_date + int(tightness_factor * sum_pro_time),  # due date
       7     "None"              # completion time placeholder     # completion time placeholder

| 名字   | 含义                      |
| ---- | ----------------------- |
| ops  | 所有operation组成的二维列表      |
| r    | ops里的某一行operation       |
| r[1] | 当前operation的第2列（op_idx） |


"""