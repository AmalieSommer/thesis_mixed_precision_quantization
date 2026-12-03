from optimum.onnxruntime import (
    ORTQuantizer,
    QuantizationConfig,
    ORTModelForSpeechSeq2Seq,
    QuantizationMode
)
from onnxruntime.quantization import (
    QuantType,
    QuantFormat,
    matmul_nbits_quantizer
)
from optimum.onnx.graph_transformations import merge_decoders
import argparse


def quantize_8bit(model_path: str, model_component_path: str, external_data: bool, bits: QuantFormat, output_path: str) -> str | None:

    if bits != QuantType.QInt8:
        return None

    model = ORTModelForSpeechSeq2Seq.from_pretrained(model_id=model_path)
    quantizer = ORTQuantizer.from_pretrained(
        model_or_path=model,
        file_name=model_component_path
    )
    quant_config = QuantizationConfig(
        is_static=False,
        format=QuantFormat.QOperator,
        weights_dtype=bits,
        operators_to_quantize=['MatMul'],
        mode=QuantizationMode.IntegerOps
    )

    quant_path = quantizer.quantize(
        quantization_config=quant_config,
        save_dir=output_path,
        use_external_data_format=external_data
    )
    return quant_path


def quantize_4bit(model_path: str, bits: int, external_data: bool, output_path: str) -> str | None:
    if bits != 4:
        return None

    try:
        quant_config = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
            block_size=128,
            is_symmetric=True,
            quant_format=QuantFormat.QOperator,
            accuracy_level=bits,
            bits=bits,
            op_types_to_quantize=('MatMul')
        )
        quant = matmul_nbits_quantizer.MatMulNBitsQuantizer(
            model=model_path,
            algo_config=quant_config
        )
        quant.process()
        quant.model.save_model_to_file(
            output_path=output_path,
            use_external_data_format=external_data
        )
    except Exception:
        raise Exception('Something went wrong...')
    finally:
        return output_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--model', help='The path to the model to be quantized.')
    parser.add_argument('-f', '--file', help='The filename of the model component.')
    parser.add_argument('-b', '--bits', required=True, type=int, choices=[4, 8], help='Choose the desired bit-width of the model.')
    parser.add_argument('-o', '--output', help='The path to save the resulting quantized model.')
    parser.add_argument('--merge', nargs=2, help='When quantizing the decoder, you should merge the 2 decoder files')
    
    args = parser.parse_args()
    if args.model == None:
        raise Exception('Missing model path!')
    if args.bits not in [4, 8]:
        raise Exception('Bits must be either 4 or 8!')
    if args.output == None:
        raise Exception('Missing an output path!')

    use_external_data = True if 'encoder' in args.model else False
    if args.bits == 4:
        quantize_4bit(
            model_path=args.model,
            bits=4,
            external_data=use_external_data,
            output_path=args.output
        )
    if args.bits == 8:
        quantize_8bit(
            model_path=args.model,
            model_component_path=args.file,
            external_data=use_external_data,
            bits=8,
            output_path=args.output
        )

    if args.merge != None:
        merge_decoders(
            decoder=args.merge[0],
            decoder_with_past=args.merge[1],
            strict=False,
            save_path=args.output
        )
