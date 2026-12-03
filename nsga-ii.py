import pymoo
import pandas as pd
import numpy as np
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
import onnx
from onnx import TensorProto
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.visualization.scatter import Scatter
import argparse
import matplotlib.pyplot as plt
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.decomposition.asf import ASF
import json
import matplotlib.pyplot as plt



class CustomProblem(ElementwiseProblem):
    def __init__(
        self,
        data: pd.DataFrame,
        n_layers: int,
        n_obj: int = 3,
        memory_limit: float = None
    ):

        self.data = data
        self.n_layers = n_layers

        # Define available configurations
        self.configs = ["w32a32", "w8a8", "w4a32"]

        # Preserve node ordering
        self.layers = data["layer"].drop_duplicates().tolist()

        # Create objective lookup tables
        self.duration = (
            data.pivot(
                index="layer",
                columns="config",
                values="dur"
            )
            .loc[self.layers, self.configs]
            .to_numpy()
        )

        self.memory = (
            data.pivot(
                index="layer",
                columns="config",
                values="mb"
            )
            .loc[self.layers, self.configs]
            .to_numpy()
        )

        self.kl = (
            data.pivot(
                index="layer",
                columns="config",
                values="kl_val"
            )
            .loc[self.layers, self.configs]
            .to_numpy()
        )

        self.memory_limit = memory_limit

        super().__init__(
            n_var=n_layers,
            n_obj=n_obj,
            n_ieq_constr=1 if memory_limit is not None else 0,
            xl=0,
            xu=len(self.configs) - 1,
            vtype=int
        )

    def _evaluate(self, x, out):
        indices = x.astype(int)
        node_indices = np.arange(self.n_layers)
        f_d = np.sum(self.duration[node_indices, indices])
        f_m = np.sum(self.memory[node_indices, indices])
        f_kl = np.sum(self.kl[node_indices, indices])

        out["F"] = [f_d, f_m, f_kl]

        if self.memory_limit is not None:
            out["G"] = [f_m - self.memory_limit]



def save_pairwise_objectives(res):
    objectives = [
        (0, 1, "Duration", "Memory", "plots/duration_vs_memory.png"),
        (0, 2, "Duration", "KL divergence", "plots/duration_vs_kl.png"),
        (1, 2, "Memory", "KL divergence", "plots/memory_vs_kl.png"),
    ]

    for x_idx, y_idx, x_label, y_label, filename in objectives:
        plt.figure(figsize=(7, 5))
        plt.scatter(res.F[:, x_idx], res.F[:, y_idx], alpha=0.7)

        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(f"{x_label} vs. {y_label}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.close()


def run_nsga2():
    df_w32 = pd.read_json("nsga-w32a32.jsonl", lines=True)
    df_w8 = pd.read_json("nsga-w8a8.jsonl", lines=True)
    df_w4 = pd.read_json("nsga-w4a32.jsonl", lines=True)

    df = pd.concat(
        [df_w32, df_w8, df_w4],
        ignore_index=True
    )

    # Average repeated measurements
    df = (
        df.groupby(["layer", "config"], as_index=False)
        .agg({
            "dur": "mean",
            "mb": "mean",
            "kl_val": "mean"
        })
    )

    print("Number of unique layers:", df["layer"].nunique())
    print("Number of configurations:", df["config"].unique())

    print(
        df.groupby("config")["layer"].nunique()
    )

    print("Missing values:")
    print(df.isna().sum())
    
    problem = CustomProblem(
        data=df,
        n_layers=232
    )

    print(f'Layers: {problem.layers}')

    algorithm = NSGA2(
        pop_size=200,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
        mutation=PM(prob=1/285, eta=20, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True
    )

    res = minimize(
        problem,
        algorithm,
        termination=('n_gen', 500),
        seed=42,
        verbose=True
    )

    F_opt = get_optimal_config(res=res)

    with open('mp-ptq.jsonl', 'a') as file:
        for a, b in zip(problem.layers, res.X[F_opt]):
            print(f'Layer: {a}, Val: {b}')
            record = {'layer': a, 'config': problem.configs[b]}
            file.write(json.dumps(record) + '\n')

    return res
    


DTYPE_BYTES = {
    TensorProto.FLOAT: 4,
    TensorProto.INT8: 1,
    TensorProto.UINT8: 1,
    TensorProto.INT32: 4,
    TensorProto.INT64: 8,
    TensorProto.FLOAT16: 2,
    TensorProto.BFLOAT16: 2
}

LAYER_TYPES = [
    'k_proj',
    'v_proj',
    'q_proj',
    'fc1',
    'fc2',
    'out_proj'
]

def node_weight_mb(model_onnx_path: str):
    model = onnx.load(model_onnx_path, load_external_data=False)

    bytes = {}
    for init in model.graph.initializer:
        num_elem = 1
        for dim in init.dims:
            num_elem *= dim
        bytes[init.name] = num_elem * DTYPE_BYTES.get(init.data_type, 0)

    node_mb = pd.DataFrame(columns=['name', 'mb'])
    for i, node in enumerate(model.graph.node):
        if not any([True  if m in node.name else False for m in LAYER_TYPES]) or 'matmul' not in str.lower(node.name):
            continue
        total_bytes = sum(bytes.get(input, 0) for input in node.input)
        if total_bytes > 0:
            mem = total_bytes / (1024 ** 2)
            node_name = node.name.split('MatMul_')[0] + 'MatMul'
            node_mb.loc[i] = [node_name, mem]

    mb_df = node_mb.groupby(['name'], as_index=False).agg(mb=('mb', np.mean))
    print(f'Before... {node_mb.shape}\n After... {mb_df.shape}')
    return mb_df.reset_index(drop=True)




def node_duration_sec(data_path: str, block_type: str = 'encoder'):
    df = pd.read_json(data_path)
    sub_df = df[(df['name'].str.contains('|'.join(LAYER_TYPES), regex=True)) & (df['name'].str.contains('MatMul', regex=False))].reset_index(drop=True)
    sub_df['name'] = sub_df['name'].str.split('MatMul_').str[0] + 'MatMul'
    if block_type == 'decoder':
        sub_df = sub_df.groupby(['name'], as_index=False).agg(dur=('dur', np.mean))
    return sub_df[['name', 'dur']]




def node_kl_div(data_path: str, block_type: str = 'encoder'):
    df = pd.read_json(data_path, lines=True)
    df = df[df['model_type'].str.contains(block_type)].reset_index(drop=True)
    return df[['layer', 'kl_val']].reset_index(drop=True)




def combine_dfs(kl_df: pd.DataFrame, latency_df: pd.DataFrame, mem_df: pd.DataFrame, config_type: str = 'w8a8'):
    df_temp = pd.merge(mem_df, latency_df, on='name')
    df_final = pd.merge(df_temp, kl_df, left_on='name', right_on='layer')
    return df_final




def append_dfs(encoder: pd.DataFrame, decoder: pd.DataFrame, config_type: str = 'w8a8'):
    df = pd.concat([encoder, decoder], axis=0).reset_index(drop=True)
    df['config'] = config_type
    return df



def process_config_file(
        kl_filepath: str, 
        latency_enc_filepath: str, 
        model_enc_filepath: str,
        latency_dec_filepath: str,
        model_dec_filepath: str, 
        output_filepath: str, 
        config_type: str = 'w32a32'):
    node_kl_enc = node_kl_div(data_path=kl_filepath, block_type='encoder')
    node_dur_enc = node_duration_sec(data_path=latency_enc_filepath)
    weights_mb_enc = node_weight_mb(model_onnx_path=model_enc_filepath)

    encoder_final = combine_dfs(
        kl_df=node_kl_enc,
        latency_df=node_dur_enc,
        mem_df=weights_mb_enc
    )
    
    node_dur_dec = node_duration_sec(data_path=latency_dec_filepath, block_type='decoder')
    node_kl_dec = node_kl_div(data_path=kl_filepath, block_type='decoder')
    weights_mb_dec = node_weight_mb(model_onnx_path=model_dec_filepath)
    decoder_final = combine_dfs(
        kl_df=node_kl_dec,
        latency_df=node_dur_dec,
        mem_df=weights_mb_dec
    )

    final_df = append_dfs(encoder=encoder_final, decoder=decoder_final, config_type=config_type)
    final_df.to_json(path_or_buf=output_filepath, orient='records', lines=True)



def plot_selected_solution(res, idx):
    objectives = [
        (0, 1, "Duration", "Memory"),
        (0, 2, "Duration", "KL divergence"),
        (1, 2, "Memory", "KL divergence"),
    ]

    # Create 3D scatter plot
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Pareto front
    ax.scatter(
        res.F[:, 0],
        res.F[:, 1],
        res.F[:, 2],
        label="Pareto front",
        alpha=0.6
    )

    # Selected solution
    ax.scatter(
        res.F[idx, 0],
        res.F[idx, 1],
        res.F[idx, 2],
        color="red",
        marker="*",
        s=250,
        label="Selected solution"
    )

    ax.set_xlabel("Duration")
    ax.set_ylabel("Memory")
    ax.set_zlabel("KL divergence")
    ax.set_title("3D Pareto Frontier")

    ax.legend()
    plt.tight_layout()
    plt.show()

    for x_idx, y_idx, x_label, y_label in objectives:
        plt.figure(figsize=(7, 5))

        # Complete Pareto front
        plt.scatter(
            res.F[:, x_idx],
            res.F[:, y_idx],
            label="Pareto front",
            alpha=0.6
        )

        # Selected solution
        plt.scatter(
            res.F[idx, x_idx],
            res.F[idx, y_idx],
            color="red",
            marker="*",
            s=200,
            label="Selected solution",
            zorder=5
        )

        plt.xlabel(x_label)
        plt.ylabel(y_label)
        plt.title(f"{x_label} vs. {y_label}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()


def get_optimal_config(res):
    F = res.F
    ideal = F.min(axis=0)
    nadir = F.max(axis=0)

    F_norm = (F - ideal) / (nadir - ideal)
    weights = np.array([0.33, 0.33, 0.34])

    decomp = ASF()
    I = decomp(F_norm, weights).argmin()
    return I

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--models', type=str, nargs=2, help='Pass the encoder and decoder onnx filepaths.')
    parser.add_argument('-kl', '--kl_score', type=str, help='Pass the data paths for the kl divergence scores (One for the encoder and one for the decoder).')
    parser.add_argument('-l', '--latency',type=str, nargs=2, help='Pass the data paths for the latency values (One for the encoder and one for the decoder).')
    parser.add_argument('-o', '--output', type=str, help='Pass the filepath to write the results to.')
    parser.add_argument('-c', '--config', type=str, help='Pass what type of configuration the model has.')

    args = parser.parse_args()

    res = run_nsga2()
    #I = get_optimal_config(res=res)
    #plot_selected_solution(res, idx=I)

    process_config_file(
        kl_filepath=args.kl_score,
        latency_enc_filepath=args.latency[0],
        model_enc_filepath=args.models[0],
        latency_dec_filepath=args.latency[1],
        model_dec_filepath=args.models[1],
        output_filepath=args.output,
        config_type=args.config
    )
