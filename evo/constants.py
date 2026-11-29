from string import Template


# File patterns and identifiers
SKEL_FILENAME = 'skel_graph.graph'
TREE_SEG_FILENAME = 'tree_seg.npy'
EM_FILE_FILENAME = 'reg_bench_em_input.npy'
CAMERA_FILENAME = 'camera_calib.npz'
VIDEO_FILENAME = 'video.mp4'
ANN_FILENAME = 'Manual_GT'
METADATA_FILENAME = 'metadata.json'
METADATA_SKEL_KEY = 'skel_name'
METADATA_CAL_KEY = 'cath_name'

rb_name_format = Template("${group}_${frame_idx}_${serial_num}")

# Dataset split names
TRAIN_SPLIT = 'train'
VAL_SPLIT = 'validation'
TEST_SPLIT = 'test'

# Evaluation 
N_A = 'N/A'
GT_KEY = 'gt'
PRED_KEY = 'pred'
CT_KEY = 'ct'
CASE_ID_KEY = 'case_id'
MEAN_ROW_ID = 'MEAN'
MAX_ROW_ID = 'MAX'
MEDIAN_ROW_ID = 'MEDIAN'
STD_ROW_ID = 'STD'
MM_SUFFIX = '_mm'

# Segmentation
GT_SEG_FILENAME = 'correctred_annotation'
PRED_SEG_FILENAME = 'seg'
CT_SUBDIR = 'CT'
CT_VOLUME_FILENAME = 'ctvolume'
PLEURA_BIT = 128
PLEURA_MASK_THRESHOLD = 127
