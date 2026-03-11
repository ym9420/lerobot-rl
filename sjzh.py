from pathlib import Path
import shutil
import json
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REF = Path("/root/autodl-tmp/lerobot/datasets/pick_lemon_into_paperbox")
SRC = Path("/root/autodl-tmp/lerobot/datasets/blue_towel")
DST = Path("/root/autodl-tmp/lerobot/datasets/blue_towel_aligned")

# ----------------------------
# helpers
# ----------------------------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def sorted_files(root: Path, suffix: str):
    return sorted([p for p in root.rglob(f"*{suffix}") if p.is_file()])

def fixed_list_f32(arr_2d, list_len: int):
    """arr_2d: (N, list_len) -> FixedSizeList<float32>[list_len]"""
    arr = np.asarray(arr_2d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != list_len:
        raise ValueError(f"Expected shape (N,{list_len}), got {arr.shape}")
    flat = pa.array(arr.reshape(-1), type=pa.float32())
    return pa.FixedSizeListArray.from_arrays(flat, list_len)

def list_f64(vals):
    return pa.array([list(map(float, v)) for v in vals], type=pa.list_(pa.float64()))

def list_i64(vals):
    return pa.array([list(map(int, v)) for v in vals], type=pa.list_(pa.int64()))

def nested_img_stat_placeholder(n, v=0.0):
    """
    Return an array with type: list<list<list<double>>> (exactly 3 nested list levels)
    Each row value is [[[v, v, v]]].
    """
    value = [[[float(v), float(v), float(v)]]]  # 3-level nested lists
    data = [value for _ in range(n)]
    typ = pa.list_(pa.list_(pa.list_(pa.float64())))
    return pa.array(data, type=typ)


def compute_quantiles(x, qs):
    x = np.asarray(x, dtype=np.float64)
    return np.quantile(x, qs, axis=0)

# ----------------------------
# 0) prepare destination
# ----------------------------
if DST.exists():
    shutil.rmtree(DST)
ensure_dir(DST)

# copy videos as-is (if present)
if (SRC / "videos").exists():
    shutil.copytree(SRC / "videos", DST / "videos")

# copy meta/info.json & meta/stats.json initially (we may overwrite some)
ensure_dir(DST / "meta")
for fn in ["info.json", "stats.json"]:
    sp = SRC / "meta" / fn
    if sp.exists():
        shutil.copy2(sp, DST / "meta" / fn)

# ----------------------------
# 1) Align data parquet: keep only REF 7 columns and enforce types
# ----------------------------
ref_data_cols = ["action", "observation.state", "timestamp", "frame_index", "episode_index", "index", "task_index"]

src_data_files = sorted_files(SRC / "data", ".parquet")
ensure_dir(DST / "data" / "chunk-000")

# We assume single chunk for now; preserve original relative paths
for sp in src_data_files:
    rel = sp.relative_to(SRC)
    dp = DST / rel
    ensure_dir(dp.parent)

    df = pd.read_parquet(sp, engine="pyarrow")

    # Keep only required columns (drop any observation.images.* columns in data parquet)
    missing = [c for c in ref_data_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"[DATA] Missing required columns in {sp}: {missing}")

    df = df[ref_data_cols].copy()

    # Enforce dtypes
    # timestamp float32
    df["timestamp"] = df["timestamp"].astype(np.float32)

    # indices int64
    for c in ["frame_index", "episode_index", "index", "task_index"]:
        df[c] = df[c].astype(np.int64)

    # action/state fixed_size_list[14] float32
    # df columns are list-like; convert to (N,14)
    action = np.stack(df["action"].apply(lambda x: np.asarray(x, dtype=np.float32)).to_list(), axis=0)
    state  = np.stack(df["observation.state"].apply(lambda x: np.asarray(x, dtype=np.float32)).to_list(), axis=0)

    if action.shape[1] != 14 or state.shape[1] != 14:
        raise RuntimeError(f"[DATA] Expected action/state len=14, got action={action.shape}, state={state.shape} in {sp}")

    table = pa.table({
        "action": fixed_list_f32(action, 14),
        "observation.state": fixed_list_f32(state, 14),
        "timestamp": pa.array(df["timestamp"].to_numpy(), type=pa.float32()),
        "frame_index": pa.array(df["frame_index"].to_numpy(), type=pa.int64()),
        "episode_index": pa.array(df["episode_index"].to_numpy(), type=pa.int64()),
        "index": pa.array(df["index"].to_numpy(), type=pa.int64()),
        "task_index": pa.array(df["task_index"].to_numpy(), type=pa.int64()),
    })

    pq.write_table(table, dp)

print("[OK] data parquet aligned")

# ----------------------------
# 2) Align meta/tasks.parquet to REF style
#   REF: columns ['task_index', '__index_level_0__'] with pandas index semantics
# ----------------------------
src_tasks = SRC / "meta" / "tasks.parquet"
if not src_tasks.exists():
    raise RuntimeError("[META] src meta/tasks.parquet missing")

df_tasks = pd.read_parquet(src_tasks, engine="pyarrow")

# SRC has columns ['task_index','task'] ; convert to REF style
if "task_index" not in df_tasks.columns:
    raise RuntimeError("[META] tasks.parquet has no task_index")

if "task" in df_tasks.columns:
    task_str = df_tasks["task"].astype(str).to_list()
else:
    # fallback: create dummy task names
    task_str = [f"task_{i}" for i in df_tasks["task_index"].to_list()]

df_ref_tasks = pd.DataFrame({
    "task_index": df_tasks["task_index"].astype(np.int64).to_numpy(),
    "__index_level_0__": np.asarray(task_str, dtype=object),
})

ensure_dir(DST / "meta")
pq.write_table(pa.Table.from_pandas(df_ref_tasks, preserve_index=False), DST / "meta" / "tasks.parquet")
print("[OK] tasks.parquet aligned")

# ----------------------------
# 3) Rebuild meta/episodes parquet using REF schema as template
#   We will:
#   - derive episodes from SRC meta/episodes (start_index/end_index)
#   - map each episode to data/chunk_index=0, data/file_index=0 (single file assumption)
#   - map videos: use file_index = episode_index (or sequential), chunk_index=0
#   - from/to timestamp from data rows in that episode range
#   - fill stats/action and stats/state with real values
#   - fill image stats with placeholders but correct nested types
# ----------------------------
ref_ep_path = sorted_files(REF / "meta" / "episodes", ".parquet")[0]
ref_ep_schema = pq.read_table(ref_ep_path).schema

src_ep_files = sorted_files(SRC / "meta" / "episodes", ".parquet")
if not src_ep_files:
    raise RuntimeError("[META] src meta/episodes/*.parquet missing")

df_ep = pd.read_parquet(src_ep_files[0], engine="pyarrow")

# SRC episode meta columns: ['episode_index','episode_id','task_index','num_frames','start_index','end_index','start_time']
need_cols = ["episode_index", "task_index", "start_index", "end_index"]
for c in need_cols:
    if c not in df_ep.columns:
        raise RuntimeError(f"[META] src episodes missing column: {c}")

# Load aligned data table to compute timestamps/stats
# (Assume single data parquet file for simplicity; extendable if needed.)
aligned_data_files = sorted_files(DST / "data", ".parquet")
data_df = pd.read_parquet(aligned_data_files[0], engine="pyarrow")

# Ensure index is consistent with dataset index
# We'll use "index" column as dataset index; it should be contiguous for offline data
data_df = data_df.sort_values("index").reset_index(drop=True)

# Prepare video file indices by listing actual mp4 files (if present)
video_keys = [
    "observation.images.left_wrist",
    "observation.images.right_wrist",
    "observation.images.top",
]
video_file_map = {}
for vk in video_keys:
    vdir = DST / "videos" / vk / "chunk-000"
    if vdir.exists():
        files = sorted(vdir.glob("file-*.mp4"))
        video_file_map[vk] = files
    else:
        video_file_map[vk] = []

n_eps = len(df_ep)
rows = {}

def add_col(name, arr):
    rows[name] = arr

# Basic columns
episode_index = df_ep["episode_index"].astype(np.int64).to_numpy()
add_col("episode_index", pa.array(episode_index, type=pa.int64()))

# tasks as list<string> (REF expects list<string>)
task_idx = df_ep["task_index"].astype(np.int64).to_numpy()
task_names = df_ref_tasks.set_index("task_index")["__index_level_0__"].to_dict()
tasks_list = [[task_names.get(int(t), f"task_{int(t)}")] for t in task_idx]
add_col("tasks", pa.array(tasks_list, type=pa.list_(pa.string())))

start_index = df_ep["start_index"].astype(np.int64).to_numpy()
end_index   = df_ep["end_index"].astype(np.int64).to_numpy()
length      = (end_index - start_index + 1).astype(np.int64)
add_col("length", pa.array(length, type=pa.int64()))

# data mapping (single chunk/file)
add_col("data/chunk_index", pa.array(np.zeros(n_eps, dtype=np.int64), type=pa.int64()))
add_col("data/file_index",  pa.array(np.zeros(n_eps, dtype=np.int64), type=pa.int64()))

# dataset_from_index / dataset_to_index follow SRC start/end_index
add_col("dataset_from_index", pa.array(start_index, type=pa.int64()))
add_col("dataset_to_index",   pa.array(end_index, type=pa.int64()))

# videos mapping
for vk in video_keys:
    add_col(f"videos/{vk}/chunk_index", pa.array(np.zeros(n_eps, dtype=np.int64), type=pa.int64()))
    # file_index: map by episode order (0..n_eps-1) if enough files, else 0
    if len(video_file_map[vk]) >= n_eps:
        v_file_index = np.arange(n_eps, dtype=np.int64)
    else:
        v_file_index = np.zeros(n_eps, dtype=np.int64)
    add_col(f"videos/{vk}/file_index", pa.array(v_file_index, type=pa.int64()))

    # timestamps: derive from data timestamps within [start_index, end_index]
    from_ts = []
    to_ts = []
    for s, e in zip(start_index, end_index):
        seg = data_df[(data_df["index"] >= s) & (data_df["index"] <= e)]
        if len(seg) == 0:
            from_ts.append(0.0); to_ts.append(0.0)
        else:
            from_ts.append(float(seg["timestamp"].min()))
            to_ts.append(float(seg["timestamp"].max()))
    add_col(f"videos/{vk}/from_timestamp", pa.array(from_ts, type=pa.float64()))
    add_col(f"videos/{vk}/to_timestamp",   pa.array(to_ts, type=pa.float64()))

# stats columns: we will compute for action/state/timestamp/frame_index/episode_index/index/task_index
# and fill image stats placeholders matching REF types.
def episode_slice(s, e):
    return data_df[(data_df["index"] >= s) & (data_df["index"] <= e)]

qs = [0.01, 0.10, 0.50, 0.90, 0.99]

# action/state are fixed_size_list -> pandas reads as object arrays; reconstruct (N,14) for each episode
def get_mat(series):
    return np.stack(series.apply(lambda x: np.asarray(x, dtype=np.float64)).to_list(), axis=0)

for feat in ["action", "observation.state"]:
    mins=[]; maxs=[]; means=[]; stds=[]; counts=[]; q01=[]; q10=[]; q50=[]; q90=[]; q99=[]
    for s, e in zip(start_index, end_index):
        seg = episode_slice(s, e)
        if len(seg) == 0:
            mins.append([0.0]*14); maxs.append([0.0]*14); means.append([0.0]*14); stds.append([0.0]*14)
            counts.append([0]*14); q01.append([0.0]*14); q10.append([0.0]*14); q50.append([0.0]*14); q90.append([0.0]*14); q99.append([0.0]*14)
            continue
        mat = get_mat(seg[feat])
        mins.append(mat.min(axis=0).tolist())
        maxs.append(mat.max(axis=0).tolist())
        means.append(mat.mean(axis=0).tolist())
        stds.append(mat.std(axis=0, ddof=0).tolist())
        counts.append([int(mat.shape[0])] * mat.shape[1])
        qq = compute_quantiles(mat, qs)
        q01.append(qq[0].tolist()); q10.append(qq[1].tolist()); q50.append(qq[2].tolist()); q90.append(qq[3].tolist()); q99.append(qq[4].tolist())

    add_col(f"stats/{feat}/min",  list_f64(mins))
    add_col(f"stats/{feat}/max",  list_f64(maxs))
    add_col(f"stats/{feat}/mean", list_f64(means))
    add_col(f"stats/{feat}/std",  list_f64(stds))
    add_col(f"stats/{feat}/count", list_i64(counts))
    add_col(f"stats/{feat}/q01", list_f64(q01))
    add_col(f"stats/{feat}/q10", list_f64(q10))
    add_col(f"stats/{feat}/q50", list_f64(q50))
    add_col(f"stats/{feat}/q90", list_f64(q90))
    add_col(f"stats/{feat}/q99", list_f64(q99))

# scalar stats for timestamp/frame_index/episode_index/index/task_index (REF stores lists)
scalar_feats = ["timestamp", "frame_index", "episode_index", "index", "task_index"]
for feat in scalar_feats:
    mins=[]; maxs=[]; means=[]; stds=[]; counts=[]; q01=[]; q10=[]; q50=[]; q90=[]; q99=[]
    for s, e in zip(start_index, end_index):
        seg = episode_slice(s, e)
        if len(seg) == 0:
            mins.append([0.0]); maxs.append([0.0]); means.append([0.0]); stds.append([0.0])
            counts.append([0]); q01.append([0.0]); q10.append([0.0]); q50.append([0.0]); q90.append([0.0]); q99.append([0.0])
            continue
        x = seg[feat].to_numpy().astype(np.float64)
        mins.append([float(x.min())])
        maxs.append([float(x.max())])
        means.append([float(x.mean())])
        stds.append([float(x.std(ddof=0))])
        counts.append([int(x.shape[0])])
        qq = np.quantile(x, qs)
        q01.append([float(qq[0])]); q10.append([float(qq[1])]); q50.append([float(qq[2])]); q90.append([float(qq[3])]); q99.append([float(qq[4])])

    # frame_index/episode_index/index/task_index in REF sometimes use int64 for min/max, but list<double> is tolerated.
    add_col(f"stats/{feat}/min",  list_f64(mins))
    add_col(f"stats/{feat}/max",  list_f64(maxs))
    add_col(f"stats/{feat}/mean", list_f64(means))
    add_col(f"stats/{feat}/std",  list_f64(stds))
    add_col(f"stats/{feat}/count", list_i64(counts))
    add_col(f"stats/{feat}/q01", list_f64(q01))
    add_col(f"stats/{feat}/q10", list_f64(q10))
    add_col(f"stats/{feat}/q50", list_f64(q50))
    add_col(f"stats/{feat}/q90", list_f64(q90))
    add_col(f"stats/{feat}/q99", list_f64(q99))

# image stats placeholders (types must match REF: list<list<list<double>>> for min/max/mean/std/qXX, count is list<int64>)
for vk in video_keys:
    for stat in ["min","max","mean","std","q01","q10","q50","q90","q99"]:
        add_col(f"stats/{vk}/{stat}", nested_img_stat_placeholder(n_eps, v=0.0))
    add_col(f"stats/{vk}/count", pa.array([[0] for _ in range(n_eps)], type=pa.list_(pa.int64())))

# meta/episodes/chunk_index and file_index (REF includes these)
add_col("meta/episodes/chunk_index", pa.array(np.zeros(n_eps, dtype=np.int64), type=pa.int64()))
add_col("meta/episodes/file_index",  pa.array(np.zeros(n_eps, dtype=np.int64), type=pa.int64()))

# Build table following REF schema column order. Any missing REF columns will raise.
arrays_in_order = []
names_in_order = []
for field in ref_ep_schema:
    name = field.name
    if name not in rows:
        raise RuntimeError(f"[EPISODES] Missing required REF column in rebuilt episodes: {name}")
    arrays_in_order.append(rows[name].cast(field.type))
    names_in_order.append(name)

ep_table = pa.table(arrays_in_order, names=names_in_order)

dst_ep_dir = DST / "meta" / "episodes" / "chunk-000"
ensure_dir(dst_ep_dir)
pq.write_table(ep_table, dst_ep_dir / "file-000.parquet")
print("[OK] meta/episodes aligned with REF schema template")

print("\nAll done. New dataset at:", DST)
PY
