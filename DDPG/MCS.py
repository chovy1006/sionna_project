import numpy as np
import Configurations as cfg

def calculate(t_slot, UEs):

    # 從 packet queue 中隨機取出 n 個( 規格設定 slot 最多只能擺幾個UE )
    UEs_index = np.arange(len(UEs))
    # np.random.seed(cfg.seed_value)
    np.random.shuffle(UEs_index)
    # UEs_index = UEs_index[:cfg.MAX_UE_IN_SLOT] # 目前版本為全部計算

    to_be_schedule = []
    for i in UEs_index :
        to_be_schedule.append(UEs[i])

    # 計算 mcs 格子 (MinMax): 最小化連續格子需求 最大化 MCS identifier
    mcs_quality = {}
    for ue in to_be_schedule:
        t_slot_mcs = ue['mcs'][t_slot]
        mcs_score = [0] * len(t_slot_mcs)
        score = 0
        score_pointer = 0
        for i in range(len(t_slot_mcs)):
            if i == 0 :
                continue

            m_v = t_slot_mcs[i]
            base_value = t_slot_mcs[score_pointer]
            if (i == len(t_slot_mcs) - 1):
                mcs_score[score_pointer:] = [base_value << score] * (len(t_slot_mcs) - score_pointer)
            else:
                mcs_score[score_pointer:i] = [base_value << score] * (i - score_pointer)
            if m_v == t_slot_mcs[i - 1]:
                score += 1
            else:
                score_pointer, score = i, 0

        s_set = {}
        for s in set(mcs_score):
            s_index = [i for i, x in enumerate(mcs_score) if x == s]
            s_set[ ( s >> len(s_index) - 1) ] = s_index

        # 若UE沒有連續格子, 則取依序取可用的單格最大MCS
        if (not bool(s_set)):
            s_set = {t_slot_mcs[i]: [i] for i in range(len(t_slot_mcs))}
            s_set = dict(
                [(int(k), s_set[k]) for k in sorted(s_set.keys(), reverse=True)])

            # 整合計算降 MCS 的 RB
            T = []
            for s in s_set.keys():
                rb = s_set[s]
                T = rb+T
                s_set[s] = T

        mcs_quality[ue['ue_identifier']] = s_set



    # ue -> mcs -> continue resource block
    return mcs_quality

def calculate_continue_mcs_id_resource_block(t_slot_mcs) :
    mcs_score = [0] * len(t_slot_mcs)

    score = 0
    score_pointer = 0
    for i in range(len(t_slot_mcs)):
        if i == 0:
            continue

        m_v = t_slot_mcs[i]
        base_value = t_slot_mcs[score_pointer]
        if (i == len(t_slot_mcs) - 1):
            mcs_score[score_pointer:] = [base_value << score] * (len(t_slot_mcs) - score_pointer)
        else:
            mcs_score[score_pointer:i] = [base_value << score] * (i - score_pointer)
        if m_v == t_slot_mcs[i - 1]:
            score += 1
        else:
            score_pointer, score = i, 0

    # scoure set
    s_set = {}
    for s in set(mcs_score):
        s_index = [i for i, x in enumerate(mcs_score) if x == s]
        s_set[(s >> len(s_index) - 1)] = s_index

    # 若UE沒有連續格子, 則取依序取可用的單格最大MCS
    if (not bool(s_set)):
        s_set = {t_slot_mcs[i]: [i] for i in range(len(t_slot_mcs))}
        s_set = dict( [(int(k), s_set[k]) for k in sorted(s_set.keys(), reverse=True)] )

        # 整合計算降 MCS 的 RB
        T = []
        for s in s_set.keys():
            rb = s_set[s]
            T = rb + T
            s_set[s] = T

    return s_set



def bs_gen_mcs_by_assign_top_mcs(top_mcs, prev_mcs_index=None):
    # setp 1 : 選最高值 mcs : init 直接random
    # setp 2 : 選連續兩個位置放 最高值 mcs : init 直接選兩個 rb, 之後每個 slot 10% 機率 left 或 right
    # 假設通道品質在 10ms 內不變, 每10個 ms 要重新骰一次 +1 / -1
    upper_bound_mcs = top_mcs
    boundary = upper_bound_mcs - 3 if upper_bound_mcs - 3 > -1 else 0
    # np.random.seed(cfg.seed_value)
    lower_bound_mcs = np.random.randint(low=0, high=boundary+1)  # gap between upper and lower of 3 MCS index

    # 預設 rb 中心點擁有連續2個 upper_bound_mcs
    # best-case : (first) lower ... median upper upper median ... low (last)
    # worst-case : (first) upper median ...low ... median upper (last)
    if prev_mcs_index is None:
        top_index = np.random.randint(cfg.PRBS)
    else:
        # np.random.seed(cfg.seed_value)
        if np.random.rand() > 0.9:
            # np.random.seed(cfg.seed_value)
            change_range = np.random.randint(low=0, high=2) - 1
            top_index = (prev_mcs_index + change_range) % cfg.PRBS
        else:
            top_index = prev_mcs_index
            return None, top_index

    t_slot_mcs = np.zeros(cfg.PRBS, dtype=int)

    t_slot_mcs[(top_index - 1) % cfg.PRBS] = upper_bound_mcs  # cfg.PRBS -1
    t_slot_mcs[top_index % cfg.PRBS] = upper_bound_mcs  # cfg.PRBS

    half_rb_of_mcs = int((cfg.SLOTS) / 2)
    for i in range(1, half_rb_of_mcs + 3):
        left_index = (top_index - 1 - i) % cfg.PRBS
        right_index = (top_index - 1 + i) % cfg.PRBS
        # np.random.seed(cfg.seed_value)
        t_slot_mcs[left_index] = \
            t_slot_mcs[(left_index + 1) % cfg.PRBS] \
                if np.random.rand(1) <= (1 - cfg.P_of_descent) \
                else t_slot_mcs[(left_index + 1) % cfg.PRBS] - 1

        t_slot_mcs[left_index] = lower_bound_mcs \
            if t_slot_mcs[left_index] < lower_bound_mcs else t_slot_mcs[left_index]
        # np.random.seed(cfg.seed_value)
        t_slot_mcs[right_index] = \
            t_slot_mcs[(right_index - 1) % cfg.PRBS] \
                if np.random.rand(1) <= (1 - cfg.P_of_descent) \
                else t_slot_mcs[(right_index - 1) % cfg.PRBS] - 1

        t_slot_mcs[right_index] = lower_bound_mcs \
            if t_slot_mcs[right_index] < lower_bound_mcs else t_slot_mcs[right_index]

    return t_slot_mcs, top_index

def gen_mcs_by_assign_top_mcs(top_mcs, prev_mcs_index=None):
    bs_tti_mcs = []
    bs_tti_mcs_index = []
    return_None = False
    for i in range(cfg.BS_NUM):
        if prev_mcs_index is None:
            t_slot_mcs, top_index = bs_gen_mcs_by_assign_top_mcs(top_mcs[i])
        else:
            t_slot_mcs, top_index = bs_gen_mcs_by_assign_top_mcs(top_mcs[i], prev_mcs_index[i])

        bs_tti_mcs_index.append(top_index)

        if t_slot_mcs is not None:
            bs_tti_mcs.append(t_slot_mcs)
        else:
            return_None = True

    if return_None:
        return None, bs_tti_mcs_index


    return bs_tti_mcs, bs_tti_mcs_index




def gen_mcs(frequency=1):
    # setp 1 : 選最高值 mcs : init 直接random
    # setp 2 : 選連續兩個位置放 最高值 mcs : init 直接選兩個 rb, 之後每個 slot 10% 機率 left 或 right
    result = []
    # 假設通道品質在 10ms 內不變, 每10個 ms 要重新骰一次 +1 / -1
    # np.random.seed(cfg.seed_value)
    upper_bound_mcs = np.random.randint(len(cfg.MCS_INDEX_TABLE))
    # np.random.seed(cfg.seed_value)
    lower_bound_mcs = np.random.randint(upper_bound_mcs-3 if upper_bound_mcs-3 >0 else 1) # gap between upper and lower of 3 MCS index

    # 預設 rb 中心點擁有連續2個 upper_bound_mcs
    # best-case : (first) lower ... median upper upper median ... low (last)
    # worst-case : (first) upper median ...low ... median upper (last)
    top_index = np.random.randint(cfg.PRBS)
    t_slot_mcs = np.zeros(cfg.PRBS, dtype=int)

    for slot in range(cfg.SLOTS):
        # 預設 rb 中心點擁有連續2個 upper_bound_mcs
        # best-case : (first) lower ... median upper upper median ... low (last)
        # worst-case : (first) upper median ...low ... median upper (last)
        # np.random.seed(cfg.seed_value)
        top_index = np.random.randint(cfg.PRBS)
        t_slot_mcs = np.zeros(cfg.PRBS, dtype=int)

        t_slot_mcs[(top_index-1) % cfg.PRBS] = upper_bound_mcs # cfg.PRBS -1
        t_slot_mcs[top_index % cfg.PRBS] = upper_bound_mcs # cfg.PRBS

        half_rb_of_mcs = int((cfg.SLOTS) / 2)
        for i in range(1,half_rb_of_mcs+3):
            left_index = (top_index-1-i) % cfg.PRBS
            right_index = (top_index-1+i) % cfg.PRBS
            # np.random.seed(cfg.seed_value)
            t_slot_mcs[left_index] = \
                t_slot_mcs[(left_index + 1) % cfg.PRBS] \
                    if np.random.rand(1) <= (1-cfg.P_of_descent) \
                    else t_slot_mcs[(left_index + 1) % cfg.PRBS] - 1

            t_slot_mcs[left_index] = lower_bound_mcs \
                if t_slot_mcs[left_index] < lower_bound_mcs else t_slot_mcs[left_index]
            # np.random.seed(cfg.seed_value)
            t_slot_mcs[right_index] = \
                t_slot_mcs[(right_index - 1) % cfg.PRBS] \
                    if np.random.rand(1) <= (1 - cfg.P_of_descent) \
                    else t_slot_mcs[(right_index - 1) % cfg.PRBS] - 1

            t_slot_mcs[right_index] = lower_bound_mcs \
                if t_slot_mcs[right_index] < lower_bound_mcs else t_slot_mcs[right_index]

        result.append(t_slot_mcs)

    result = result * frequency

    return result


def new_mcs_method(prev_TTI_chosen, UE_queue, sequence, t_slot):
    """
    # assign new msc
    :param prev_TTI_chosen: previous one chosen UE for TTI, TTI has N resource blocks where N defined in cfg.PRBS
    :param UE_queue: current in queue whom want to join schedule
    :param sequence: ???
    :param t_slot : current t_slot
    :return: void
    """

    # do something before calculate if you need

    # get each queue
    pass