EMBEDDING_MODEL = "huyydangg/DEk21_hcmute_embedding"
EMBEDDING_DIMS = 768
BATCH_SIZE = 32
QDRANT_BATCH_SIZE = 100
DEFAULT_SIMILARITY_TOP_K = 3

RERANKER_MODEL = "BAAI/bge-reranker-base"
DEFAULT_INITIAL_TOP_K = 10  
DEFAULT_FINAL_TOP_K = 3     
DEFAULT_RERANK_THRESHOLD = None

Seq2Seq = "/workspace/vietocr_onnx/config/vgg-seq2seq.yml"
CNN_ONNX = "/workspace/vietocr_onnx/weight/cnn.onnx"
ENCODER_ONNX = "/workspace/vietocr_onnx/weight/encoder.onnx"
DECODER_ONNX = "/workspace/vietocr_onnx/weight/decoder.onnx"