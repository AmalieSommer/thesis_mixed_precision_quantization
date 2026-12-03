import onnxruntime as ort
import onnx
import librosa
import os
import time
import pandas as pd
from transformers import WhisperProcessor
from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
import torch
import numpy as np
import torch.nn.functional as F
from onnxruntime.quantization import QuantType
import tempfile
import shutil
from onnxruntime.quantization import quantize_dynamic
import gc
from sklearn.model_selection import train_test_split
import json
from data import CustomDataset, custom_collate_fn
from torch.utils.data import DataLoader
from pathlib import Path
import onnxruntime as ort
from dotenv import load_dotenv
from onnxruntime.quantization import (
    matmul_nbits_quantizer,
    quant_utils,
    QuantFormat
)
from optimum.onnxruntime import ORTConfig, ORTQuantizer


##############The local data paths###############
load_dotenv()
TEST_RES_FOLDER = os.getenv('RES_PATH')
DATA_PATH = os.getenv('WA_PATH')
ENCODER_PATH = os.getenv('ENCODER_BASE_MODEL')
DECODER_PATH = os.getenv('DECODER_BASE_MODEL')
BASE_TENSOR_PATH = os.getenv('BASE_TENSOR_PATH')
#################################################


def prep_data(
        data_path: str, 
        metadata_path: str,
        target_sr: int = 16000
        ) -> DataLoader:
    """
    Prepare the data split that is used for calculating the KL Divergence.

        Parameters:
            data_path (str): The path to the audio segments.
            metadata_path (str): The path to the dataset metadata, a single jsonl file.
            target_sr (int): The sample rate of the audio segments.
        
        Returns:
            test_dataloader (DataLoader): The dataloader to iterate.
    """
    df = pd.read_json(path_or_buf=metadata_path, lines=True)
    df.loc[df['sid'].str.contains('INTERVIEWER'), 'speaker'] = 'interviewer'

    df['strat_group'] = (
    df['gender'].astype(str) + '_' +
    df['speaker'].astype(str)
    )

    _, test = train_test_split(
        df,
        train_size=0.987,
        stratify=df['strat_group'],
        random_state=42
    )
    
    test_data = CustomDataset(dataset_dir=data_path)
    test_data.annotations = test.reset_index(drop=True)
    test_dataloader = DataLoader(
        dataset=test_data,
        batch_size=4,
        shuffle=False,
        collate_fn=custom_collate_fn
    )
    return test_dataloader
  


def save_batch_tensor(tensor: torch.tensor, dir_path: str, batch: int = None) -> None:
    """
    Save the intermediate batch tensor from running batched inference.

        Parameters:
            tensor (torch.tensor): The probability tensor to save.
            dir_path (str): The path to the directory containing the tensors.
            batch (int): The batch number.
    """
    if batch is None:
        filepath = f'tensor.pt'
    else:
        filepath = f'tensor_batch_{batch}.pt'
    filepath = os.path.join(dir_path, filepath)
    torch.save(tensor, filepath)



def infer(model_path: str, data: DataLoader, sr: int = 16000) -> None:
    """
    Function to create the baseline batch tensors, which are meant to be used as a measure for comparison during layer-wise sensitivity analysis 
    with KL divergence.

        Parameters:
            model_path (str): Path to model. Either local path or name of remote HF repository.
            data (DataLoader): The dataloader to iterate.
            sr (int): The target sample rate of the audio segments.
    """
    fp32_tensors_dir = Path('C:\\Users\\ATHO0358\\Documents\\base_tensors')

    session_opt = ort.SessionOptions()
    session_opt.intra_op_num_threads = 6
    session_opt.inter_op_num_threads = 1
    model = ORTModelForSpeechSeq2Seq.from_pretrained(model_id=model_path, session_options=session_opt)
    processor = WhisperProcessor.from_pretrained(pretrained_model_name_or_path=model_path)
    
    with torch.no_grad():
        for idx, batch in enumerate(data):
            print(f'Batch id: {idx}')
            inputs = processor(batch['inputs'].numpy(), sampling_rate=sr, padding='max_length', return_tensors='pt').input_features
            labels = processor.tokenizer(batch['texts'], padding=True, return_tensors='pt').input_ids
            output = model(
                        input_features=inputs,
                        decoder_input_ids=labels
                    ).logits
            ref_probs = F.softmax(output, dim=-1)
            print(f'Output Shape: {ref_probs.shape}')
            save_batch_tensor(
                tensor=ref_probs,
                dir_path=fp32_tensors_dir,
                batch=idx
            )

    del model, processor
    gc.collect()


def layerwise_inference(
        data: DataLoader,
        model_path: str,
        tensors_path: Path,
        sr: int = 16000,
):
    """
    Run the layer-wise inference step using ONNX Runtime SessionOpt.

        Parameters:
            data (DataLoader): The data loader to iterate.
            model_path (str): Path to the model. Either path to a local folder or the name of a remote HF repository.
            tensor_path (str): Path to the local folder containing the baseline batch tensors.
            sr (int): The target audio segment sample rate.
        
        Returns:
            res (dict): The dictionary result containing the kl-score and walltime of running the inference step on the layer-wise quantized model.
    """
    session_opt = ort.SessionOptions()
    session_opt.intra_op_num_threads = 6
    session_opt.inter_op_num_threads = 1
    model = ORTModelForSpeechSeq2Seq.from_pretrained(model_id=model_path, session_options=session_opt)
    processor = WhisperProcessor.from_pretrained(pretrained_model_name_or_path=model_path)

    full_precision_tensors = os.listdir(tensors_path)
    kl_results = []
        
    with torch.no_grad():
        start_time = time.perf_counter()

        for idx, batch in enumerate(data):    
            print(f'Batch id: {idx}')

            inputs = processor(batch['inputs'].numpy(), sampling_rate=sr, padding='max_length', return_tensors='pt').input_features
            labels = processor.tokenizer(batch['texts'], padding=True, return_tensors='pt').input_ids
            print(f'Inputs Shape: {inputs.shape}')
            print(f'Labels Shape: {labels.shape}')
            output = model(
                input_features=inputs,
                decoder_input_ids=labels
            ).logits
            print(f'Output Shape: {output.shape}')

            ref_probs = F.log_softmax(output, dim=-1)
            quant_probs = torch.nan_to_num(ref_probs, neginf=-10000.0)

            saved_tensor_name = f'tensor_batch_{idx}.pt'
            if saved_tensor_name in full_precision_tensors:
                saved_tensor_path = os.path.join(tensors_path, saved_tensor_name)
                print(f'Loaded tensor: {saved_tensor_path}')

                fp32_tensor = torch.load(saved_tensor_path)
                print(f'FP32 Tensor Shape: {fp32_tensor.shape}')
                kl_pq = F.kl_div(quant_probs, fp32_tensor, reduction='sum').item()
                kl_results.append(kl_pq)
                print(f'KL Score for batch: {idx} is: {kl_pq}')

    runtime = time.perf_counter() - start_time
    total_kl = sum(kl_results)
    avg_kl = total_kl / len(kl_results) * 4 # The total number of samples is the number of batches * batch_size, which is 4.

    res = {
        'kl_val': avg_kl,
        'walltime': runtime
    }

    model.encoder.session.end_profiling()
    model.decoder.session.end_profiling()

    if hasattr(model, 'encoder') and hasattr(model.encoder, 'session'):
        print('Model has attribute: Encoder')
        model.encoder.session = None
    if hasattr(model, 'decoder') and hasattr(model.decoder, 'session'):
        print('Model has attribute: Decoder')
        model.decoder.session = None

    del model, processor
    gc.collect()
    return res


# TODO: Should be removed.... It is not used any longer.
def intermediate(node, matmul_layer_types):
    for l_type in matmul_layer_types:
        if l_type in node.name:
            print(node.name)
            return node.name


def run_uniform_quant_model(model_path: str, data_path: str, results_path: str, model_type: str):
    # Prepare the subset of data to run through the layer-wise quantized models:
    loader = prep_data(data_path=data_path, metadata_path=os.path.join(data_path, 'metadata.jsonl'))

    with open(results_path, 'a') as res_file:
        # Then run inference on the temporarily generated quantized model:
        res = layerwise_inference(
            data=loader,
            model_path=model_path,
            tensors_path=BASE_TENSOR_PATH
        )
        res['model_type'] = model_type
        
        print(f'Result: {res}')
        res_file.write(json.dumps(res) + '\n')


# TODO: Rename to standard 'main' since it no longer runs on just the decoder!
def main_decoder(data_samples, path: str, results_path: str, model_component: str, bits: int):
    model_dir = os.path.dirname(path)
    model = onnx.load(path, load_external_data=False) # Set to false, as it only need the node names which do not require the external data file.

    df = pd.read_json(results_path, lines=True)
    use_external_data = True if model_component == 'encoder' else False


    matmul_layer_types = [
        'k_proj',
        'v_proj',
        'q_proj',
        'fc1',
        'fc2',
        'out_proj'
    ]
    # Create a temp dir to hold the dynamically quantized models at each iteration:
    with open(results_path, 'a') as res_file:
        with tempfile.TemporaryDirectory(prefix='layerwise-quant-') as tempdir:
            base_path = path.split("\\")[-1]
            model_output_path = os.path.join(tempdir, base_path)
            print(f'Base path: {base_path}')
            print(f'Output path: {model_output_path}')
            # First copy all non-onnx files to the temp directory:

            files_to_keep = set()
            for file in os.listdir(path=model_dir):
                if (base_path.split('.')[0] not in file):
                    files_to_keep.add(file)
                    shutil.copy(src=os.path.join(model_dir, file), dst=tempdir)


            print(f'Files in tempdir: {files_to_keep}')
            for node in model.graph.node:
                quant_node = None
                if df['layer'].str.contains(node.name).any():
                    print(f'Skipping: {node.name}')
                    continue
                
                if 'MatMul' in node.name:
                    for l_type in matmul_layer_types:
                        if l_type in node.name:
                            print(node.name)
                            quant_node = node.name
                            break

                if quant_node is None: 
                    continue
                        
                try:
                    print(f'Node name: {node.name}')
                    if bits == 4:
                        nodes_to_exclude = [
                            node.name for node in model.graph.node 
                            if quant_node not in node.name
                        ]
                        quant_config = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
                            is_symmetric=True,
                            accuracy_level=bits,
                            quant_format=QuantFormat.QOperator,
                            op_types_to_quantize=("MatMul",)
                        )
                        quant = matmul_nbits_quantizer.MatMulNBitsQuantizer(
                            model=path,
                            bits=bits,
                            algo_config=quant_config,
                            nodes_to_include=[quant_node],
                            nodes_to_exclude=nodes_to_exclude
                        )
                        quant.process()
                        quant.model.save_model_to_file(
                            output_path=model_output_path,
                            use_external_data_format=use_external_data
                        )
                    elif bits == 8:
                        quantize_dynamic(
                            model_input=path,
                            model_output=model_output_path,
                            weight_type=QuantType.QInt8,
                            nodes_to_quantize=[quant_node],
                            use_external_data_format=use_external_data
                        )

                    # Then run inference on the temporarily generated quantized model:
                    res = layerwise_inference(
                        data=data_samples,
                        model_path=tempdir,
                        tensors_path=BASE_TENSOR_PATH
                    )
                    res['model_type'] = 'decoder'
                    res['layer'] = quant_node
                    
                    print(f'Result: {res}')
                    res_file.write(json.dumps(res) + '\n')
                except:
                    raise Exception('Quantization failed...')
                finally:
                    print(f'Files to keep: {files_to_keep}')
                    for file in os.listdir(tempdir):
                        if file not in files_to_keep:
                            filepath = os.path.join(tempdir, file)
                            if os.path.isfile(filepath):
                                print(f'is a file: {filepath}')
                                os.remove(filepath)
                            else:
                                print(f'is not a file: {filepath}')

                    dir_size_gb = sum(
                    os.path.getsize(os.path.join(tempdir, f))
                    for f in os.listdir(tempdir)
                    if os.path.isfile(os.path.join(tempdir, f))
                    ) / (1024 ** 3)
                    print(f"Tempdir size: {dir_size_gb:.2f} GB")



# TODO: Should be removed.... It is not used any longer.
def main(data_samples, path: str, results_path: str, model_component: str, bits: int):
    model_dir = os.path.dirname(path)
    model = onnx.load(path, load_external_data=False)

    df = pd.read_json(results_path, lines=True)
    use_external_data = True if model_component == 'encoder' else False

    matmul_layer_types = [
        'k_proj',
        'v_proj',
        'q_proj',
        'fc1',
        'fc2',
        'out_proj'
    ]


    # Create a temp dir to hold the dynamically quantized models at each iteration:
    with open(results_path, 'a') as res_file:
        with tempfile.TemporaryDirectory(prefix='layerwise-quant-') as tempdir:
            base_path = path.split("\\")[-1]
            model_output_path = os.path.join(tempdir, base_path)
            print(f'Base path: {base_path}')
            print(f'Output path: {model_output_path}')
            # First copy all non-onnx files to the temp directory:

            files_to_keep = set()
            for file in os.listdir(path=model_dir):
                if base_path.split('.')[0] not in file:
                    files_to_keep.add(file)
                    shutil.copy(src=os.path.join(model_dir, file), dst=tempdir)

            for node in model.graph.node:
                quant_node = None
                if str.lower(model_component) == 'decoder':
                    print(f'Node: {node.name}')
                    for attr_node in node.attribute[0].g.node:
                        if 'MatMul' in attr_node.name:
                            quant_node = intermediate(attr_node, matmul_layer_types)
                            break
                else:
                    if df['layer'].str.contains(node.name).any():
                        print(f'Skipping: {node.name}')
                        continue
                    if not ('MatMul' in node.name):
                        continue

                    
                    if 'MatMul' in node.name:
                        for l_type in matmul_layer_types:
                            if l_type in node.name:
                                quant_node = node.name
                                break
                    if quant_node is None: 
                        continue

                try:
                    print(f'Node name: {quant_node}')
                    if bits == 4:
                        nodes_to_exclude = [
                            node.name for node in model.graph.node 
                            if quant_node not in node.name
                        ]
                        print(f'Nodes to exclude: {nodes_to_exclude}')
                        quant_config = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
                            is_symmetric=True,
                            accuracy_level=bits,
                            quant_format=QuantFormat.QOperator,
                            op_types_to_quantize=("MatMul",)
                        )
                        quant = matmul_nbits_quantizer.MatMulNBitsQuantizer(
                            model=path,
                            bits=bits,
                            algo_config=quant_config,
                            nodes_to_include=[quant_node],
                            nodes_to_exclude=nodes_to_exclude
                        )
                        quant.process()
                        quant.model.save_model_to_file(
                            output_path=model_output_path,
                            use_external_data_format=use_external_data
                        )
                    elif bits == 8:
                        quantize_dynamic(
                            model_input=path,
                            model_output=model_output_path,
                            weight_type=QuantType.QInt8,
                            nodes_to_quantize=[quant_node],
                            use_external_data_format=use_external_data
                        )

                    # Then run inference on the temporarily generated quantized model:
                    res = layerwise_inference(
                        data=data_samples,
                        model_path=tempdir,
                        tensors_path=BASE_TENSOR_PATH
                    )
                    res['model_type'] = model_component
                    res['layer'] = quant_node
                    
                    print(f'Result: {res}')
                    res_file.write(json.dumps(res) + '\n')
                except:
                    raise Exception('Quantization failed...')
                finally:
                    print(f'Files to keep: {files_to_keep}')
                    for file in os.listdir(tempdir):
                        if file not in files_to_keep:
                            filepath = os.path.join(tempdir, file)
                            if os.path.isfile(filepath):
                                print(f'is a file: {filepath}')
                                os.remove(filepath)
                            else:
                                print(f'is not a file: {filepath}')

                    dir_size_gb = sum(
                    os.path.getsize(os.path.join(tempdir, f))
                    for f in os.listdir(tempdir)
                    if os.path.isfile(os.path.join(tempdir, f))
                    ) / (1024 ** 3)
                    print(f"Tempdir size: {dir_size_gb:.2f} GB")
            


def run_pipeline(
        datapath: str, 
        quant_model_path: str, 
        res_filename: str,
        bits: int = 8
        ):
    # Prepare the subset of data to run through the layer-wise quantized models:
    loader = prep_data(data_path=datapath, metadata_path=os.path.join(datapath, 'metadata.jsonl'))
    # Run the pipeline for computing the layer-wise KL divergence for the quantized models:
    main_decoder(
        data_samples=loader,
        path=quant_model_path,
        results_path=res_filename,
        model_component='encoder',
        bits=bits
        )

import onnx

def list_nodes(model, prefix="main"):
    for node in model.g.node:
        if node.op_type in ("MatMul", "Gather"):
            print(f"[{prefix}] {node.op_type}: {node.name}")
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                list_nodes(attr, prefix=f"{prefix}/{node.name}.{attr.name}")    


if __name__ == "__main__":
    torch.set_num_threads(6)
    """
    run_pipeline(
        datapath=DATA_PATH,
        quant_model_path=ENCODER_PATH,
        res_filename=os.path.join(TEST_RES_FOLDER, 'results-kl-divergence-w4a32.jsonl'),
        bits=4
    )
    """

    run_uniform_quant_model(
        model_path='saved_models\\whisper-onnx-w8a8',
        data_path=DATA_PATH,
        results_path='results-uniform-w8a8.jsonl',
        model_type='w8a8'
    )

    """
    full_precision_tensors = os.listdir()
    full_precision_tensor = full_precision_tensors[1]
    print(f'Loaded tensor: {full_precision_tensors}')
    
    loader = prep_data()

    # Process the reference KL value of the baseline model:
    output_scores = infer(
        model_path='saved_models\\whisper-onnx-baseline', 
        data=loader
    )
    """
    