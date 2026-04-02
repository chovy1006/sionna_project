import operator
import numpy as np
import Actions as ats
from Traffic import TrafficClasses as traf
from pathlib import Path
# ML data set ratio
# ML_TRAIN_DATA_RATIO = 0.2
# ML_TEST_DATA_RATIO = 1-ML_TRAIN_DATA_RATIO

# Scheduler settings
BS_NUM = 4
Bs_Pos = [
            [30, 30],
            [30, 70],
            [70, 30],
            [70, 70],
            [30, 50],
            [70, 50],
            [50, 30],
            [50, 70],
        ]
MAX_UE_IN_SCHEDULER = 200
# MAX_UE_IN_SLOT_PERCENTAGE = 0.5 # 50%
MAX_UE_IN_SLOT_PERCENTAGE = 0.75 # 100%
THRESHOLD_HIGH_QUALITY_UE = 0.75 # 75% of MAX_UE_IN_SCHEDULER
THRESHOLD_LOW_QUALITY_UE = 0.25 # 25% of MAX_UE_IN_SCHEDULER
# MAX_UE_IN_SLOT = int(np.ceil(MAX_UE_IN_SCHEDULER * MAX_UE_IN_SLOT_PERCENTAGE))

# Slot settings (numerology = 1)
PRBS = 24
SLOTS = 20  # 20 slot in 1 frame
MS_PER_SLOT = 0.5

# Slot settings (numerology = 2)
# PRBS = 11
# SLOTS = 40  # 20 slot in 1 frame
# MS_PER_SLOT = 0.25

# Slot settings
RE_SYMBOLS = 14 # 2 slots(Normal CP)
RE_SUBCARRIRES = 12
RB_LENGTH = RE_SYMBOLS * RE_SUBCARRIRES

# Parameters settings
CONTROL_CHANNEL_SYMBOLS = 24
REFERENCE_SIGNAL_SYMBOLS = 12
DL_RES = RB_LENGTH - CONTROL_CHANNEL_SYMBOLS - REFERENCE_SIGNAL_SYMBOLS # symbols of 1 sub-frame
UL_RES =  RB_LENGTH - REFERENCE_SIGNAL_SYMBOLS

# Modulation settings
ORDER_QPSK = 2
ORDER_16QAM = 4
ORDER_64QAM = 6

# MCS table settings
MCS_INDEX_TABLE = {
    0 :  {'order': ORDER_QPSK, 'coding_rate': 120, 'efficiency': 0.2344, 'dl_size': 0.2344*DL_RES, 'ul_size': 0.2344*UL_RES},
    1 :  {'order': ORDER_QPSK, 'coding_rate': 157, 'efficiency': 0.3066, 'dl_size': 0.3066*DL_RES, 'ul_size': 0.3066*UL_RES},
    2 :  {'order': ORDER_QPSK, 'coding_rate': 193, 'efficiency': 0.377, 'dl_size': 0.377*DL_RES, 'ul_size': 0.377*UL_RES},
    3 :  {'order': ORDER_QPSK, 'coding_rate': 251, 'efficiency': 0.4902, 'dl_size': 0.4902*DL_RES, 'ul_size': 0.4902*UL_RES},
    4 :  {'order': ORDER_QPSK, 'coding_rate': 308, 'efficiency': 0.6016, 'dl_size': 0.6016*DL_RES, 'ul_size': 0.6016*UL_RES},
    5 :  {'order': ORDER_QPSK, 'coding_rate': 379, 'efficiency': 0.7402, 'dl_size': 0.7402*DL_RES, 'ul_size': 0.7402*UL_RES},
    6 :  {'order': ORDER_QPSK, 'coding_rate': 449, 'efficiency': 0.877, 'dl_size': 0.877*DL_RES, 'ul_size': 0.877*UL_RES},
    7 :  {'order': ORDER_QPSK, 'coding_rate': 526, 'efficiency': 1.0273, 'dl_size': 1.0273*DL_RES, 'ul_size': 1.0273*UL_RES},
    8 :  {'order': ORDER_QPSK, 'coding_rate': 602, 'efficiency': 1.1758, 'dl_size': 1.1758*DL_RES, 'ul_size': 1.1758*UL_RES},
    9 :  {'order': ORDER_QPSK, 'coding_rate': 679, 'efficiency': 1.3262, 'dl_size': 1.3262*DL_RES, 'ul_size': 1.3262*UL_RES},
    10 : {'order': ORDER_16QAM, 'coding_rate': 340, 'efficiency': 1.3281, 'dl_size': 1.3281*DL_RES, 'ul_size': 1.3281*UL_RES},
    11 : {'order': ORDER_16QAM, 'coding_rate': 378, 'efficiency': 1.4766, 'dl_size': 1.4766*DL_RES, 'ul_size': 1.4766*UL_RES},
    12 : {'order': ORDER_16QAM, 'coding_rate': 434, 'efficiency': 1.6953, 'dl_size': 1.6953*DL_RES, 'ul_size': 1.6953*UL_RES},
    13 : {'order': ORDER_16QAM, 'coding_rate': 490, 'efficiency': 1.9141, 'dl_size': 1.9141*DL_RES, 'ul_size': 1.9141*UL_RES},
    14 : {'order': ORDER_16QAM, 'coding_rate': 533, 'efficiency': 2.1602, 'dl_size': 2.1602*DL_RES, 'ul_size': 2.1602*UL_RES},
    15 : {'order': ORDER_16QAM, 'coding_rate': 616, 'efficiency': 2.4063, 'dl_size': 2.4063*DL_RES, 'ul_size': 2.4063*UL_RES},
    16 : {'order': ORDER_16QAM, 'coding_rate': 658, 'efficiency': 2.5703, 'dl_size': 2.5703*DL_RES, 'ul_size': 2.5703*UL_RES},
    17 : {'order': ORDER_64QAM, 'coding_rate': 438, 'efficiency': 2.5664, 'dl_size': 2.5664*DL_RES, 'ul_size': 2.5664*UL_RES},
    18 : {'order': ORDER_64QAM, 'coding_rate': 466, 'efficiency': 2.7305, 'dl_size': 2.7305*DL_RES, 'ul_size': 2.7305*UL_RES},
    19 : {'order': ORDER_64QAM, 'coding_rate': 517, 'efficiency': 3.0293, 'dl_size': 3.0293*DL_RES, 'ul_size': 3.0293*UL_RES},
    20 : {'order': ORDER_64QAM, 'coding_rate': 567, 'efficiency': 3.3223, 'dl_size': 3.3223*DL_RES, 'ul_size': 3.3223*UL_RES},
    21 : {'order': ORDER_64QAM, 'coding_rate': 616, 'efficiency': 3.6094, 'dl_size': 3.6094*DL_RES, 'ul_size': 3.6094*UL_RES},
    22 : {'order': ORDER_64QAM, 'coding_rate': 666, 'efficiency': 3.9023, 'dl_size': 3.9023*DL_RES, 'ul_size': 3.9023*UL_RES},
    23 : {'order': ORDER_64QAM, 'coding_rate': 791, 'efficiency': 4.2129, 'dl_size': 4.2129*DL_RES, 'ul_size': 4.2129*UL_RES},
    24 : {'order': ORDER_64QAM, 'coding_rate': 772, 'efficiency': 4.5234, 'dl_size': 4.5234*DL_RES, 'ul_size': 4.5234*UL_RES},
    25 : {'order': ORDER_64QAM, 'coding_rate': 822, 'efficiency': 4.8164, 'dl_size': 4.8164*DL_RES, 'ul_size': 4.8164*UL_RES},
    26 : {'order': ORDER_64QAM, 'coding_rate': 873, 'efficiency': 5.1152, 'dl_size': 5.1152*DL_RES, 'ul_size': 5.1152*UL_RES},
    27 : {'order': ORDER_64QAM, 'coding_rate': 910, 'efficiency': 5.332 , 'dl_size': 5.332 *DL_RES, 'ul_size': 5.332 *UL_RES},
    28 : {'order': ORDER_64QAM, 'coding_rate': 948, 'efficiency': 5.5547, 'dl_size': 5.5547*DL_RES, 'ul_size': 5.5547*UL_RES},
}

# 5QI to MCS Packet Error Rate
QOS_PACKET_ERROR_RATE = [
    10 ** -2, # Voice, 5QI value 1
    10 ** -3, # Video conference, 5QI value 2
    10 ** -3, # Real-time gaming, 5QI value 3
    10 ** -6, # Pre-AR/VR, 5QI value 80
    10 ** -3, # Video Streaming, 5QI value 7
    10 ** -6, # Buffered Streaming, 5QI value 6
]

# 設定 MCS 下降機率, 一旦到達 lower_bound_mcs 就不再下降
P_of_descent = 0.1 # if np.random.rand(1) > (1-P_of_descent) do MCS index descent

# Requirements settings
BYTE = 8
KILO = 10**3
MEGA = 10**6
GIGA = 10**9
MAX_PACKET_SIZE = 1400 * BYTE

# Time
MILLISECOND = 10**-3
MICROSECOND = 10**-6
NANOSECOND = 10**-9

# Proportion Fair Alpha parameter
PROPORTION_CHANNEL_QUALITY_ALPHA = 0.5

# UEs Color
UES_COLOR = [ "white", "red", "blue", "green", "yellow", "purple", "orange", "green", "gray" ]

# Packet GBR weight
GBR_ALPHA = 0.5

# DDPG Settings
DDPG_LR_A = 2e-5    # learning rate for actor
DDPG_LR_C = 1e-5    # learning rate for critic
META_LR_A = 2e-5
META_LR_C = 1e-5
DDPG_GAMMA = 0.9     # reward discount
DDPG_TAU = 1e-2      # soft replacement
DDPG_REP_ITER_A = 600      # hard replacement
DDPG_REP_ITER_C = 500      # hard replacement
# DDPG_MEMORY_CAPACITY = 1000
# DDPG_BATCH_SIZE = 500
META_MEMORY_CAPACITY = 5000
DDPG_MEMORY_CAPACITY = 10000
META_BATCH_SIZE = 5000 #5000 # modify #gpu 1000
DDPG_BATCH_SIZE = 5000 #5000 # modify #gpu 1000
DDPG_EARLY_STOP = 0.9
DDPG_DROP_RATE = 0.5
seed_value = 3

def order_dict_by_value(d, desc=True):
    return {k:d[k] for k in sorted(d, key=d.get, reverse=desc)}
    # return dict( sorted(d.items(), key=lambda d:d[1], reverse=desc) )

def order_dict_by_key(d, desc=True):
    return { k:d[k] for k in sorted(d.keys(), reverse=desc)}


# output file
# DEFAULT_OUTPUT_FILE_PATH = 'report_20200707_0_att_meta_mix/'
# DEFAULT_OUTPUT_FILE_PATH = 'report_20200723_0_BS4/'
# DEFAULT_OUTPUT_FILE_PATH = 'report_20200707_0_pg_BS4/'
# DEFAULT_OUTPUT_FILE_PATH = 'report_test_att/'
DEFAULT_OUTPUT_FILE_PATH = 'report_test_0818_enc_meta/'
# DEFAULT_OUTPUT_FILE_PATH = 'report_test_0818_meta_noise3/'


   
def written_to_file(path, content, mode='w'):
   with open(path, mode) as f :
        f.write(str(content))
        f.flush()


def append_df_to_excel(filename, df, sheet_name='Sheet1', startrow=None,
                       truncate_sheet=False,
                       **to_excel_kwargs):
    """
    Append a DataFrame [df] to existing Excel file [filename]
    into [sheet_name] Sheet.
    If [filename] doesn't exist, then this function will create it.

    Parameters:
      filename : File path or existing ExcelWriter
                 (Example: '/path/to/file.xlsx')
      df : dataframe to save to workbook
      sheet_name : Name of sheet which will contain DataFrame.
                   (default: 'Sheet1')
      startrow : upper left cell row to dump data frame.
                 Per default (startrow=None) calculate the last row
                 in the existing DF and write to the next row...
      truncate_sheet : truncate (remove and recreate) [sheet_name]
                       before writing DataFrame to Excel file
      to_excel_kwargs : arguments which will be passed to `DataFrame.to_excel()`
                        [can be dictionary]

    Returns: None
    """
    from openpyxl import load_workbook

    import pandas as pd

    # ignore [engine] parameter if it was passed
    if 'engine' in to_excel_kwargs:
        to_excel_kwargs.pop('engine')

    writer = pd.ExcelWriter(filename, engine='openpyxl')

    # Python 2.x: define [FileNotFoundError] exception if it doesn't exist
    try:
        FileNotFoundError
    except NameError:
        FileNotFoundError = IOError


    try:
        # try to open an existing workbook
        writer.book = load_workbook(filename)

        # get the last row in the existing Excel sheet
        # if it was not specified explicitly
        if startrow is None and sheet_name in writer.book.sheetnames:
            startrow = writer.book[sheet_name].max_row

        # truncate sheet
        if truncate_sheet and sheet_name in writer.book.sheetnames:
            # index of [sheet_name] sheet
            idx = writer.book.sheetnames.index(sheet_name)
            # remove [sheet_name]
            writer.book.remove(writer.book.worksheets[idx])
            # create an empty sheet [sheet_name] using old index
            writer.book.create_sheet(sheet_name, idx)

        # copy existing sheets
        writer.sheets = {ws.title:ws for ws in writer.book.worksheets}
    except FileNotFoundError:
        # file does not exist yet, we will create it
        pass

    if startrow is None:
        startrow = 0

    # write out the new sheet
    df.to_excel(writer, sheet_name, startrow=startrow, **to_excel_kwargs)

    # save the workbook
    writer.save()



# Acts = ats.Actions()
Acts = None
Traffics = traf()
