



from atom.utils.common import ConstValue, ConstTuple


class MainConst:

    STATUS = ConstValue("status")
    METRIC = ConstValue("metric")
    FAILED = ConstValue("FAILED")
    RUNNING = ConstValue("RUNNING")
    SUMMARY = ConstValue("summary")
    SUCCEEDED= ConstValue("SUCCEEDED")

    LOCAL = ConstValue("Local")
    SLURM = ConstValue("Slurm")
    KUBERNETES = ConstValue("Kubernetes")

    GPUS = ConstValue("gpus")

    EVAL = ConstValue("eval")
    TEST = ConstValue("test")
    TRAIN = ConstValue("train")
    PREDICT = ConstValue("predict")
    TOTAL_LOSS = ConstValue("total_loss")
    BEST_METRIC = ConstValue("best_metric")

    SLURM_LOCALID = ConstValue("SLURM_LOCALID")


class RunnerConst():
    CPU = ConstValue("cpu")
    CUDA = ConstValue("cuda")
    TYPE = ConstValue("type")
    GROUP = ConstValue('default')

    EVAL = ConstValue("eval")
    TEST = ConstValue("test")
    TRAIN = ConstValue("train")
    PREDICT = ConstValue("predict")
    BACKTEST = ConstValue("backtest")

    RUNNER = ConstValue("main.runner")
    TRAINER = ConstValue("trainer")
    EVALUATOR = ConstValue("evaluator")
    PREPROCESSOR = ConstValue("preprocessor")
    POSTPROCESSOR = ConstValue("postprocessor")
    CHECKPOINT = ConstValue("checkpoint")
    TRACER = ConstValue("tracer")

    DYNAMIC_TRAINER = ConstValue("dynamic_trainer")
    DYNAMIC_EVALUATOR = ConstValue("dynamic_evaluator")

    LOG_PREFIX = ConstValue("atom")
    LOG_SUFFIX = ConstValue("log")
    MAIN_CONFIG = ConstValue("main")
    LOG_PATH = ConstValue("main.logs_path")
    LOG_LEVEL = ConstValue("main.log_level")
    CHECKPOINT_DIR = ConstValue("main.checkpoint_dir")
    CHECKPOINT_FRQ = ConstValue("main.checkpoint_frq")
    CHECKPOINT_MODE = ConstTuple("checkpoint_mode", "normal")
    CHECKPOINT_MODE_NORMAL = ConstValue("normal")
    CHECKPOINT_MODE_LATEST = ConstValue("latest")
    CHECKPOINT_MODE_DORMANT = ConstValue("dormant")
    CHECKPOINT_MODE_LAST = ConstValue("last")
    CHECKPOINT_DEFAULT = ConstValue("DEFAULT")

    TENSORBOARD_PATH = ConstValue("main.tensorboard_path")
    SAVE_BEST = ConstValue("main.save_best")
    SAVE_BEST_METRIC = ConstValue("main.save_best_metric")
    MAX_EPOCHS = ConstValue("main.max_epochs")

    EXPORTER = ConstValue("exporter")
    RESULT_EXPORTER = ConstValue("ResultExporter")
    TARGET_IDX_TO_EXPORT = ConstValue("main.target_idx_to_export")
    EXPORTER_RESULT_PER_BATCH = ConstValue("export_result_per_batch")
    EXPORTER_RESULT_DIR = ConstValue("export_result_dir")
    EXPORTER_EXTRA_CONTENT = ConstValue("export_extra_content")

    ROLLING = ConstValue("rolling")

    PARAMS = ConstValue("params")
    WINDOW = ConstValue("params.window")
    NUM_TARGETS = ConstValue("params.num_targets")
    SEQ_LEN = ConstValue("params.seq_len")
    FSDP_CONFI = ConstTuple("fsdp_config", {})

    CS = ConstValue("cs")
    MULTI_TASK = ConstValue("multi_task")
    S2S = ConstValue("s2s")
    RESHAPE_METRIC = ConstValue("params.reshape_metric")
    RUNNER_TYPE = ConstValue("params.runner_type")
    FRET = ConstValue("fret")
    FAUTO = ConstValue("fauto")
    FACTOR_NAME = ConstValue("params.factor_name")

    STATE = ConstValue("state")
    STEPS = ConstValue("steps")
    TEACHERS = ConstValue("teachers")
    MODEL = ConstValue("model")
    MODEL_NAME = ConstValue("model.name")
    MODEL_TYPE = ConstValue("model.type")
    MODEULE_EMBEDDING_DICT = ConstValue("module.embedding_dict")
    EMBEDDING_DICT = ConstValue("embedding_dict")
    EMB_PATH = ConstValue("emb_path")
    EMB_FREEZE = ConstValue("emb_freeze")
    LOSS_FUNC = ConstValue("loss_func")
    AUX_LOSS_FUNC = ConstValue("aux_loss_func")
    AUX_START_WEIGHT = ConstValue("aux_start_weight")
    AUX_END_WEIGHT = ConstValue("aux_end_weight")
    OPTIMIZER = ConstValue("optimizer")
    METRICS = ConstValue("model.metrics")
    EMA_UPDATE_ALPHA = ConstTuple("ema_update_alpha", None)
    EMA_FREQ = ConstValue("ema_freq")
    LR_SCHEDULER = ConstTuple("lr_scheduler", None)
    LOG_FRQ = ConstValue("model.log_feq")
    SAVE_EMA = ConstValue("model.save_ema")
    MULTI_DATASET = ConstTuple("multi_dataset", None)
    BCE_LOSS_WEIGHT = ConstValue("model.bce_loss_weight")
    BCE_GRAD_NORM = ConstValue("model.bce_grad_norm")
    BOUNDER = ConstValue("model.bounder")
    TWOSTAGE_MSE = ConstValue("model.twostage_mse")
    MAIN_ITER_COUNT = ConstTuple("main_iter_count", None)
    AUX_ITER_COUNT = ConstTuple("auto_iter_count", None)
    EVALUATOR_NAME = ConstTuple("evaluator_name", None)
    PROCESSOR_NAME = ConstTuple("processor_name", None)
    OPTIMIZE_LONGIC = ConstTuple("optimize_longic", None)
    EVALUATE_INFO = ConstTuple("evaluate_info", None)

    FEATURES = ConstValue("features")
    SEP_FEATURES = ConstTuple("seperate_featureset", False)
    FEATURE_SHAPE = ConstValue("features.shape")
    ALL_LABELS = ConstValue("labels.all_labels")
    LABEL_DEFS = ConstValue("labels.label_defs")
    ALL_FEATURES = ConstValue("features.all_features")
    FEATURE_DEFS = ConstValue("features.feature_defs")

    DEFAULT_WORLD_RANK = ConstValue(0)

    DATA = ConstValue("data")
    DATA_PATH = ConstValue("data_path")
    DATA_TYPE = ConstValue("data_type")
    MODEL_PATH = ConstValue("model_path")
    DATA_PATTERN = ConstValue("data_pattern")
    SYNC_PER_N_BATCH = ConstValue("sync_per_n_batch")

    MDNPY = ConstValue("mdnpy")

    BATCH = ConstValue("batch")
    EPOCH = ConstValue("epoch")
    SAMPLER = ConstValue("sampler")
    BATCH_IDX = ConstValue("batch_idx")
    STATE_DICT = ConstValue("state_dict")
    BATCH_SIZE = ConstValue("batch_size")
    TINY_BATCH_SIZE = ConstValue("tiny_batch_size")

    PREDICT_SUMMARY = ConstValue("PREDICT_SUMMARY")
    TRAIN_SUMMARY = ConstValue("TRAIN_SUMMARY")
    TEST_SUMMARY = ConstValue("TEST_SUMMARY")
    EVAL_SUMMARY = ConstValue("EVAL_SUMMARY")
    LOSS_EVAL = ConstValue("LOSS_EVAL")
    LOSS_TRAIN = ConstValue("LOSS_TRAIN")

    TARGET = ConstValue("target")
    TOTAL_LOSS = ConstValue("total_loss")
    BEST_METRIC = ConstValue("best_metric")
    WORLD_RANK = ConstValue("world_rank")
    EXPERIMENT_ID = ConstValue("experiment_id")

    SET_EPOCH = ConstValue("set_epoch")

    
    IC = ConstValue("PearsonCorrelation")
    ICALL = ConstValue("PearsonCorrelationAll")
    PNL_METRIC = ConstValue("PNL")
    TOTAL_IC = ConstValue("total_ic")
    LONG_IC = ConstValue("long_ic")
    SHORT_IC = ConstValue("short_ic")
    PNL = ConstValue("pnl")
    COMBO = ConstValue("combo")


    PT = ConstValue("pt")


    ONNX = ConstValue("onnx")
    SCRIPT = ConstValue("script")
    EXPORT = ConstValue("export")
    APOLLO = ConstValue("apollo")
    TENSORBOARD = ConstValue("tensorboard")
    EXPORT_TYPES = ConstValue([
        TENSORBOARD.value, PT.value,
        ONNX.value, SCRIPT.value, APOLLO.value])


DATASET_NAME_MAP = {
    "csv": "CSVDataSet",
    "npy": "NumpyDataSet",
    "uset": "MultiDimDataSet",
    "mdnpy": "MultiDimDataSet",
    "mdpq": "MultiDimDataSet",
    "mdmm": "MultiDimDataSet",
    "redis": "RedisDataSet",
    "kspeed": "MultiDimDataSet",
    "ib": "MultiDimDataSet",
    "multin": "SuperDataSet"
}

CLUSTER_TYPE_MAP = {
    'local': 'Local',
    'k8s': MainConst.KUBERNETES.value,
    'kube': MainConst.KUBERNETES.value,
    'kubernates': MainConst.KUBERNETES.value,
    'slurm': MainConst.SLURM.value,
}



