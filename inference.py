import os
import pandas as pd
from transformers import WhisperProcessor
from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
import torch
import time
from torch.utils.data import DataLoader
import json
import onnxruntime as ort
import argparse

from data import CustomDataset, read_data, custom_collate_fn
from memory_tracker import MemoryTracker
from dotenv import load_dotenv


load_dotenv()
W32A32_MODEL_PATH = os.getenv('W32A32_MODEL_PATH')
W8A8_MODEL_PATH = os.getenv('W8A8_MODEL_PATH')
W4A32_MODEL_PATH = os.getenv('W4A32_MODEL_PATH')
WA_PATH = os.getenv('WA_PATH')
RES_PATH = os.getenv('RES_PATH')

def inference(model, processor, metadata: pd.DataFrame, audio_dir: str, result_path: str):
    #results_dir = os.path.join('results', result_path)
    #res_file = os.path.join(results_dir, 'results.jsonl')

    test_data = CustomDataset(dataset_dir=audio_dir)
    test_data.annotations = metadata
    test_dataloader = DataLoader(
        dataset=test_data,
        batch_size=4,
        shuffle=False,
        collate_fn=custom_collate_fn
    )

    memory_tracker = MemoryTracker()

    with torch.no_grad():
        for idx, batch in enumerate(test_dataloader):
            start_time = time.perf_counter()
            memory_tracker.start()

            # Run audio through processor to get features and generate token ids
            input_features = processor(batch['inputs'].numpy(), sampling_rate=test_data.target_sr, padding=True, return_tensors='pt').input_features
            pred_ids = model.generate(input_features)

            # Decode token ids back to text
            outputs = processor.batch_decode(pred_ids, skip_special_tokens=True)
            end_time = time.perf_counter()

            # Save results to a json file
            runtime = end_time - start_time
            cpu_time = time.process_time()
            with open(result_path, 'a') as file:
                for uid, output in zip(batch['ids'], outputs):
                    sample_res = {
                        'uid': uid,
                        'hyp': output,
                        'batch_id': idx,
                        'walltime_batch': runtime,
                        'cputime_batch': cpu_time
                    }
                    
                    file.write(json.dumps(sample_res) + '\n')
            print(f'Processed batch: {idx}')    

        avg_mem, peak_mem = memory_tracker.stop()
        

        # Write the memory and energy tracked values for the full pipeline to the results file:
        mem_data = {
            'avg_mem': avg_mem,
            'peak_mem': peak_mem
        }
        with open(result_path, 'a') as file:
            file.write(json.dumps(mem_data) + '\n')


def estimate_model_performance(model_path: str, profile_filename: str, audio_dir: str, metadata: pd.DataFrame):
    test_data = CustomDataset(dataset_dir=audio_dir)
    test_data.annotations = metadata
    test_dataloader = DataLoader(
        dataset=test_data,
        batch_size=4,
        shuffle=False,
        collate_fn=custom_collate_fn
    )
    session_opt = ort.SessionOptions()
    session_opt.enable_profiling = True
    session_opt.profile_file_prefix = profile_filename
    model = ORTModelForSpeechSeq2Seq.from_pretrained(model_id=model_path, session_options=session_opt)
    processor = WhisperProcessor.from_pretrained(pretrained_model_name_or_path=model_path)
 

    # Run the profiled session:
    for i, batch in enumerate(test_dataloader):
        input_features = processor(batch['inputs'].numpy(), sampling_rate=test_data.target_sr, padding=True, return_tensors='pt').input_features
        pred_ids = model.generate(input_features)
        _ = processor.batch_decode(pred_ids, skip_special_tokens=True)
        if i == 0:
            break

    model.encoder.session.end_profiling()
    model.decoder.session.end_profiling()

def load_onnxmodel(model_path: str):
    model = ORTModelForSpeechSeq2Seq.from_pretrained(model_id=model_path)
    processor = WhisperProcessor.from_pretrained(pretrained_model_name_or_path=model_path)

    return model, processor


if __name__ == "__main__":
    torch.set_num_threads(6)
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--infer', help='Set to True to run standard model inference. Set to False, to run inference for estimating runtime performance through ONNX Runtime Logging.', type=bool, nargs=1)
    parser.add_argument('-r', '--results', help='The filepath for saving the inference results.')
    parser.add_argument('-m', '--model', help='Either the path to a local model, or the name of a remote model repo e.g. an HF repo.')
    parser.add_argument('-f', '--file', help='The filename of the logging file.')
    args = parser.parse_args()
    df = read_data(path=os.path.join(WA_PATH, 'metadata_111.jsonl'))
    if args.infer == None:
        raise Exception('Missing -i value!')
    if args.model == None:
        raise Exception('Missing a model path!')
    if args.results == None:
        raise Exception('Missing a results filename!')

    if args.infer:
        model, processor = load_onnxmodel(model_path=args.model)
        inference(
            model=model,
            processor=processor,
            metadata=df,
            audio_dir=WA_PATH,
            result_path=args.results
        )
    else:
        estimate_model_performance(
            model_path=args.model,
            profile_filename=args.file,
            audio_dir=WA_PATH,
            metadata=df
        )

    