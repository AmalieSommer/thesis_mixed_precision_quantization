import jiwer
import numpy as np
import pandas as pd
from scipy import stats
import argparse
from dotenv import load_dotenv
import os
from metrics import compute_sentence_semantic_distance


load_dotenv()
TEST_RES_FOLDER = os.getenv('RES_PATH')
DATA_PATH = os.getenv('WA_PATH')
ENCODER_PATH = os.getenv('ENCODER_BASE_MODEL')
DECODER_PATH = os.getenv('DECODER_BASE_MODEL')


def pairwise_wer(ref, hyp):
    """This should return 0 if the utterances are equal (based on WER), and 1 if any error is found."""
    clean_unicode_transform = jiwer.Compose([
        jiwer.ToLowerCase(),
        jiwer.SubstituteRegexes({r"[^\w\s]": " "}),
        jiwer.SubstituteRegexes({r"_": " "}),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords()
    ])
    output = jiwer.process_words(ref, hyp, reference_transform=clean_unicode_transform, hypothesis_transform=clean_unicode_transform)
    return output.alignments

def pairwise_cer(ref: str, hyp: str):
    """This should return 0 if the utterances are equal (based on CER), and 1 if any error is found."""
    clean_unicode_transform = jiwer.Compose([
            jiwer.ToLowerCase(),
            jiwer.SubstituteRegexes({r"[^\w\s]": " "}),
            jiwer.SubstituteRegexes({r"_": " "}),
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip(),
            jiwer.ReduceToListOfListOfChars()
        ])
    output = jiwer.process_characters(ref, hyp, reference_transform=clean_unicode_transform, hypothesis_transform=clean_unicode_transform)
    return output.alignments

def confusion_matrix(model_a: np.array, model_b: np.array):
    """
    This should construct a 2x2 confusion matrix, where cell A is the number of utterances that both models have correctly predicted.
    And cell D is the number of utterances that both models wrongly predicted the outcome, and so on. 

        Parameters:
            model_a (np.array): An array of 0s and 1s to indicate a correct or wrong utterance prediction made by model A
            model_b (np.array): An array of 0s and 1s to indicate a correct or wrong utterance prediction made by model B

        Returns:
            conf_matrix (np.array): [[tt, ft], [tf, ff]]
    """
    data = pd.DataFrame()
    data['model_a'] = model_a
    data['model_b'] = model_b

    tt, tf, ft, ff = 0, 0, 0, 0
    for _, row in data.iterrows():
        if row['model_a'] == 0 and row['model_b'] == 0:
            tt += 1
        elif row['model_a'] == 0 and row['model_b'] == 1:
            tf += 1
        elif row['model_a'] == 1 and row['model_b'] == 0:
            ft += 1
        elif row['model_a'] == 1 and row['model_b'] == 1:
            ff += 1
        else:
            continue

    print(f'tt: {tt}')
    print(f'ft: {ft}')
    print(f'tf: {tf}')
    print(f'ff: {ff}')
    res = np.array(([tt, ft], [tf, ff]))
    print(res)
    return res


def chunk_mask(alignment, reference: str | list[str]):
    mask = [False] * len(reference)
    for chunk in alignment:
        if chunk.type == 'equal':
            for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                mask[i] = True
    return mask


def align_cm(model_a_alignments, model_b_alignments, test_type, df):
    tt, tf, ft, ff = 0, 0, 0, 0
    for idx, (alignment_a, alignment_b) in enumerate(zip(model_a_alignments, model_b_alignments)):
        ref = df.at[idx, 'text']

        clean_unicode_transform = jiwer.Compose([
            jiwer.ToLowerCase(),
            jiwer.SubstituteRegexes({r"[^\w\s]": " "}),
            jiwer.SubstituteRegexes({r"_": " "}),
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip(),
        ])
        ref = clean_unicode_transform(ref)
        
        if str.lower(test_type) == 'wer':
            ref = ref.split()
        mask_a = chunk_mask(alignment=alignment_a, reference=ref)
        mask_b = chunk_mask(alignment=alignment_b, reference=ref)

        for a, b in zip(mask_a, mask_b):
            if a and b:
                tt += 1
            elif a and not b:
                tf += 1
            elif not a and b:
                ft += 1
            else:
                ff += 1
    print(f'tt: {tt}')
    print(f'ft: {ft}')
    print(f'tf: {tf}')
    print(f'ff: {ff}')
    cm = np.array(([tt, ft], [tf, ff]))
    return cm


def mcnemars_test(data_paths: list[str] | str, per_speaker: bool = False, test_type: str = 'wer'):
    """
    This should compute the McNemars Test Statistic using the confusion matrix, measuring the number of true and false utterance predictions
    between two models. 

        Parameters:
            cm (np.ndarray): The 2D array of pairwise true and false predictions
            test_type (str): To indicate whether the test is measuring CER or WER results.
        
        Returns:
            p_val (float): The p-value derived from the Chi-Square distribution
    """
    try:
        cm_s = []
        df = read_prediction_data(paths=data_paths)
        if per_speaker:
            speakers = df.loc[:, 'speaker'].unique()
            for s in speakers:
                df_s = df[df['speaker'] == s].reset_index(drop=True)
                if str.lower(test_type) == 'wer':
                    model_a_alignments = pairwise_wer(ref=df_s.iloc[:, 2].to_list(), hyp=df_s.iloc[:, 3].to_list())
                    model_b_alignments = pairwise_wer(ref=df_s.iloc[:, 2].to_list(), hyp=df_s.iloc[:, 4].to_list())
                elif str.lower(test_type) == 'cer':
                    model_a_alignments = pairwise_cer(ref=df_s.iloc[:, 2].to_list(), hyp=df_s.iloc[:, 3].to_list())
                    model_b_alignments = pairwise_cer(ref=df_s.iloc[:, 2].to_list(), hyp=df_s.iloc[:, 4].to_list())

                cm = align_cm(
                        model_a_alignments=model_a_alignments,
                        model_b_alignments=model_b_alignments,
                        test_type=test_type,
                        df=df_s
                    )
                cm_s.append((s, cm))
        else:
            if str.lower(test_type) == 'wer':
                model_a_alignments = pairwise_wer(ref=df.iloc[:, 2].to_list(), hyp=df.iloc[:, 3].to_list())
                model_b_alignments = pairwise_wer(ref=df.iloc[:, 2].to_list(), hyp=df.iloc[:, 4].to_list())
            elif str.lower(test_type) == 'cer':
                model_a_alignments = pairwise_cer(ref=df.iloc[:, 2].to_list(), hyp=df.iloc[:, 3].to_list())
                model_b_alignments = pairwise_cer(ref=df.iloc[:, 2].to_list(), hyp=df.iloc[:, 4].to_list())

            cm = align_cm(
                model_a_alignments=model_a_alignments,
                model_b_alignments=model_b_alignments,
                test_type=test_type,
                df=df
            )
            cm_s.append(('overview', cm))
    except:
        raise Exception('Failed...')
    
    res = []
    for t, cm in cm_s:
        mcnemar_statistic = (cm[0, 1] - cm[1, 0])**2 / (cm[0, 1] + cm[1, 0])
        degrees_freedom = (len(cm[0]) - 1) * (len(cm[1]) - 1)

        p_val = 1 - stats.chi2.cdf(mcnemar_statistic, degrees_freedom)
        res.append((t, mcnemar_statistic, p_val))
    return res


def assign_rank(data: pd.Series) -> np.ndarray:
    """This should take the 1D array of values and assign rank based on ascended sorting."""
    ranked = np.argsort(a=data, descending=True)
    return ranked

def sum_itemwise_rank(data: pd.DataFrame):
    """
    This should take a 2D array as input, where rows are the models being compared, 
    the columns are the individual data items from the distribution.
    """
    sum_ranks = np.zeros(len(data[0]))
    update_rank_vals = np.arange(1, len(data[0]) + 1)
    for _, row in data.iterrows():
        row_rank = assign_rank(row['walltime'])
        sum_ranks[row_rank] += update_rank_vals
        
    return sum_ranks


def read_prediction_data(paths: list[str]):
    ground_truth = pd.read_json(os.path.join("DATA_PATH", 'metadata_111.jsonl'), lines=True)
    df = ground_truth[['uid', 'speaker', 'text']].drop_duplicates().reset_index(drop=True).dropna()
    for path in paths:
        data = pd.read_json(path_or_buf=path, lines=True)
        data = data[['uid', 'hyp']].drop_duplicates().reset_index(drop=True).dropna()
        filename = path.split('\\')[-1]
        data.rename(columns={'hyp': f'hyp_{filename}'}, inplace=True)
        df = df.merge(data, how='left', on='uid')

    print(f'Final columns: {df.columns}, and Shape: {df.shape}')    
    return df


def read_performance_data(paths: list[str]) -> pd.DataFrame:
    rows = []
    for path in paths:
        data = pd.read_json(path_or_buf=path, lines=True)
        data = (
            data[['walltime_batch', 'batch_id']]
            .drop_duplicates()
            .reset_index(drop=True)
            .dropna()
        )
        rows.append(data['walltime_batch'])
    return pd.DataFrame(rows)


def read_rtf(paths: list[str]):
    rows = []
    for path in paths:
        data = pd.read_json(path_or_buf=path, lines=True)
        data = data[['walltime_batch', 'batch_id']].drop_duplicates().reset_index(drop=True).dropna()
        print(data)
        rows.append(data['walltime_batch'])
    return pd.DataFrame(rows)


def friedman_test(data_paths: list[str]):
    try:
        # It assumes the dataframe has a column named 'walltime_batch' for extracting the batch-wise walltime
        f_data = read_performance_data(paths=data_paths)
    except Exception as e:
        raise Exception(e)
    
    statistic, p_val = stats.friedmanchisquare(f_data.iloc[0], f_data.iloc[1], f_data.iloc[2])
    return statistic, p_val


def wilcoxon_test(data_paths: list[str]):
    try:
        # It assumes the dataframe has a column named 'walltime_batch' for extracting the batch-wise walltime
        f_data = read_performance_data(paths=data_paths)
    except Exception as e:
        raise Exception(e)
    
    statistic, p_val = stats.wilcoxon(f_data.iloc[0], f_data.iloc[1])
    return statistic, p_val


def paired_ttest(data_paths: list[str], model_path: str, per_speaker: bool = False):
    try:
        f_data = read_prediction_data(paths=data_paths)
        hyps = [col for col in f_data.columns if 'hyp' in col]

        cos_sims = []
        if per_speaker:
            speakers = f_data.loc[:, 'speaker'].unique()
            for s in speakers:
                df_s = f_data[f_data['speaker'] == s].reset_index(drop=True)
                cos_sims_1 = compute_sentence_semantic_distance(
                    references=df_s.loc[:, 'text'].to_numpy(),
                    hypotheses=df_s.iloc[:, 3].to_numpy(),
                    model_name=model_path
                )
                cos_sims_2 = compute_sentence_semantic_distance(
                    references=df_s.loc[:, 'text'].to_numpy(),
                    hypotheses=df_s.iloc[:, 4].to_numpy(),
                    model_name=model_path
                )
                t_stat, p_val = stats.ttest_rel(cos_sims_1, cos_sims_2)
                cos_sims.append((s, t_stat, p_val))

        else:
            cos_sims_1 = compute_sentence_semantic_distance(
                references=f_data.loc[:, 'text'].to_numpy(),
                hypotheses=f_data.iloc[:, 3].to_numpy(),
                model_name=model_path
            )
            cos_sims_2 = compute_sentence_semantic_distance(
                references=f_data.loc[:, 'text'].to_numpy(),
                hypotheses=f_data.iloc[:, 4].to_numpy(),
                model_name=model_path
            )
            t_stat, p_val = stats.ttest_rel(cos_sims_1, cos_sims_2)
            cos_sims.append(('overview', t_stat, p_val))

        return cos_sims
    except Exception as e:
            raise Exception(e)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-t', '--test', help='Write; f, for running the Friedman Test, and write; m, for running the McNemars Test, or write; w, for running the Wilcoxon Test.')
    parser.add_argument('-i', '--input', required=True, type=str, nargs='+', help='Pass one or more input data filepaths.')

    args = parser.parse_args()

    if args.test == 'f':
        inputs = args.input
        test_stat, p_val = friedman_test(data_paths=inputs)
        print(f'Friedmans Test...\n Test Statistic: {test_stat} \n P-Value: {p_val}')

    if args.test == 'w':
        inputs = args.input
        test_stat, p_val = wilcoxon_test(data_paths=inputs)
        print(f'Wilcoxon Test...\n Test Statistic: {test_stat} \n P-Value: {p_val}')


    if args.test == 'm':
        inputs = args.input
        output = mcnemars_test(inputs, per_speaker=False, test_type='wer')
        print(output)


    if args.test == 'p':
        inputs = args.input
        output = paired_ttest(inputs, per_speaker=True)
        print(output)
