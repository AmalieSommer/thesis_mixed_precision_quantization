import jiwer
from sentence_transformers import SentenceTransformer, util
import torch
import argparse
import pandas as pd
import numpy as np



def evaluate_wer(references: list[str], hypotheses: list[str]) -> tuple[float]:
    """
    This should take the true and predicted texts and compute the wer as well as the number of 
    word-wise substitutions, deletions, insertions and hits done per utterance.

        Parameters:
            references (list[str]): The list of true utterances.
            hypotheses (list[str]): The list of predicted utterances.

        Returns:
            result (tuple[float]): A tuple of wer, substitutions, deletions, insertions, hits.
    """
    clean_unicode_transform = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.SubstituteRegexes({r"[^\w\s]": " "}),
        jiwer.SubstituteRegexes({r"_": " "}),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords()
    ])
    w_output = jiwer.process_words(references, 
                                   hypotheses, 
                                   reference_transform=clean_unicode_transform, 
                                   hypothesis_transform=clean_unicode_transform
                                )
    return (
        w_output.wer,
        w_output.substitutions,
        w_output.deletions,
        w_output.insertions,
        w_output.hits
    )



def evaluate_cer(references: list[str], hypotheses: list[str]) -> tuple[float]:
    """
    This should take the true and predicted texts and compute the cer as well as the number of 
    character-wise substitutions, deletions, insertions and hits done per utterance.

        Parameters:
            references (list[str]): The list of true utterances.
            hypotheses (list[str]): The list of predicted utterances.

        Returns:
            result (tuple[float]): A tuple of cer, substitutions, deletions, insertions, hits.
    """
    clean_unicode_transform = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.SubstituteRegexes({r"[^\w\s]": " "}),
        jiwer.SubstituteRegexes({r"_": " "}),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfChars()
    ])
    c_output = jiwer.process_characters(
        reference=references,
        hypothesis=hypotheses,
        reference_transform=clean_unicode_transform,
        hypothesis_transform=clean_unicode_transform
    )

    return (
        c_output.cer,
        c_output.substitutions,
        c_output.deletions,
        c_output.insertions,
        c_output.hits
    )



def compute_sentence_semantic_distance(references, hypotheses, model_name: str = "KennethTM/MiniLM-L6-danish-encoder") -> torch.Tensor:
    """
    Calculates the Sentence Semantic Distance (1 - Cosine Similarity) 
    between reference and ASR hypothesis transcripts.

        Parameters:
            references (list[str]): The list of true utterance texts.
            hypotheses (list[str]): The list of predicted utternaces.
            model_name (str): The name of the model/sentence transformer to use.
        
        Returns:
            cosine_sims (Tensor): A tensor of the pairwise cosine similarity score between the reference and hypothesis embeddings.
    """
    clean_sentence = jiwer.Compose([
            jiwer.ToLowerCase(),
            jiwer.RemovePunctuation(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip()
        ])

    # Load Sentence Transformer model
    model = SentenceTransformer(model_name)


    references = clean_sentence(references.tolist())
    hypotheses = clean_sentence(hypotheses.tolist())

    
    # 1. Compute dense embeddings for references and hypotheses
    ref_embeddings = model.encode(references, convert_to_tensor=True, show_progress_bar=False)
    hyp_embeddings = model.encode(hypotheses, convert_to_tensor=True, show_progress_bar=False)
    
    # 2. Calculate pairwise cosine similarity along the diagonal
    # util.cos_sim returns a similarity matrix of shape [N, N]
    cosine_sims = model.similarity_pairwise(
        ref_embeddings,
        hyp_embeddings
    )

    return cosine_sims


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-w', '--wer', default=True, help='Process the Word Error Rate of the data.')
    parser.add_argument('-c', '--cer', help='Process the Character Error Rate of the data.')
    parser.add_argument('-s', '--semdist', help='Process the Sentence-based Semantic Distance of the data.')

    parser.add_argument('-pred', '--predictions', required=True, help='Pass the filepath to the saved predictions.')
    parser.add_argument('-ref', '--references', required=True, help='Pass the filepath to the saved true references.')


    args = parser.parse_args()

    if args.predictions and args.references:
        # Note that it assumes the datapath leads to a jsonl file with predictions stored as strings with access key: 'hyp'.
        preds = pd.read_json(path_or_buf=args.predictions, lines=True)
        refs = pd.read_json(path_or_buf=args.references, lines=True)

        data = pd.merge(refs, preds[['uid', 'hyp']], on='uid', how='left')
        res = None
        if args.wer is not None:
            res = evaluate_wer(references=data['text'].tolist(), hypotheses=data['hyp'].tolist())

        if args.cer is not None:
            res = evaluate_cer(references=data['text'].tolist(), hypotheses=data['hyp'].tolist())

        if args.semdist is not None:
            res = compute_sentence_semantic_distance(references=data['text'], hypotheses=data['hyp'])
            res = 1 - res.mean().item()

        if res is not None:
            print(f'For path: {args.predictions}\n Results: {res}')
        else:
            print('No result was computed...')
