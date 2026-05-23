sudo docker builder prune -a -f

curl -X POST "http://43.217.186.40:8004/vietocr/predict"   -F "file=@/home/ubuntu/aip-main/23-api-serve-vietocr-onnx/sample_data/deskewed-2019_12_17_dinh_ngoc_anh_201912171124175_6.jpg"

curl -X POST "http://43.217.186.40:8004/vietocr/predict"   -F "file=@/home/ubuntu/aip-main/23-api-serve-vietocr-onnx/sample_data/65010.jpg"
curl -X POST "http://43.217.186.40:8004/vietocr/predict"   -F "file=@/home/ubuntu/aip-main/23-api-serve-vietocr-onnx/sample_data/2019_10_04_tran_quang_dung_201910041118369_29.jpg"



