# Benchmarking Quantized Danish ASR Models
## An Evaluation of ReducedPrecision Techniques in Constrained Settings
This thesis explores the impact that quantization has on feasibility based on latency, memory and accuracy.

### Link to the collection of quantized models on Huggingface
https://huggingface.co/collections/AmalieSommer/quantized-whisper


## Commands
This will outline the commands to run for different purposes.
### Inference Commands
To run inference on an existing model, run the following example:
```
python inference.py -i True -m AmalieSommer/whisper-turbo-da-w8a8 -r results/result_filename.jsonl
```
Or replace the -m AmalieSommer/whisper-turbo-da-w8a8 with a path to a local model.

To run inference for estimating the runtime of each node, as a pre-requisite for performing hardware-aware quantization, run the following example command:
```
python inference.py -i False -m AmalieSommer/whisper-turbo-da-w8a8 -r results/result_filename.jsonl -f logs/logger_filename.json
```
That command will run a short inference on a small subset of the dataset in order to estimate runtime per node and save those logs to a json file.

### Quantization Commands
To perform standard uniform quantization on an existing model, run any of the following two example commands.

Note that quantizing a seq2seq model requires quantizing the encoder and decoder separately. Also to quantize a seq2seq model using ONNX Runtime, you must ensure to convert the chosen model (e.g. a PyTorch model) to an ONNX format first. If the PyTorch model is a Seq2Seq model, the ONNX converted format will contain separate encoder and decoder files. Furthermore, for efficient decoding, it will have two decoder files; (1) decoder_model.onnx and (2) decoder_with_past_model.onnx, where they are automatically combined into one decoder_merged.onnx file, if using Optimum ONNX Runtime for model conversion.

Start by downloading the chosen model from Huggingface (this is required before quantization): 
```
huggingface-cli download <your-copied-model> --local-dir ./path/to/your/dir
```
For performing weight-only INT4 quantization:
```
python quantize.py --model ./path/to/your/dir/encoder_model.onnx --bits 4 --output saved_quant_models/<quantized-model-name>
```
For performing weight and activation INT8 quantization:
```
python quantize.py --model ./path/to/your/dir --file encoder_model.onnx --bits 8 --output saved_models/
```
When running quantization on the decoder of a Seq2Seq model, you must run the following command to merge the two decoder ONNX files into one merged file:
```
python quantize.py --merge ./path/to/your/dir/decoder_model.onnx ./path/to/your/dir/decoder_with_past_model.onnx
```
It is important that the second arg is the decoder_with_past_model.onnx file!

