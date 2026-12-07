"""Central Milestone 2 configuration settings."""

CHUNK_SIZE_WORDS = 150
CHUNK_OVERLAP_WORDS = 30

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BASE_QA_MODEL = "bert-base-cased"
PRETRAINED_QA_MODEL = "deepset/bert-base-cased-squad2"
LOCAL_FINETUNED_DIR = "models/bert-squad2-local"

TOP_K = 5
MAX_SEQUENCE_TOKENS = 384
WINDOW_STRIDE_TOKENS = 128
MAX_QUESTION_TOKENS = 64
MAX_ANSWER_TOKENS = 30

DEFAULT_THRESHOLD = -6.9
THRESHOLD_FILE = "results/threshold.json"
DEFAULT_INDEX_DIR = "indexes/default"
