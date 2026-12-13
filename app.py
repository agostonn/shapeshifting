from pathlib import Path
import json
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

import feature_engineering as fe

st.set_page_config(page_title="Shape-shifting Houses Comfort Factor Predictions", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
LABELS_PATH = BASE_DIR / "labels.csv"
JOBLIBS_PATH = BASE_DIR / "joblibs.txt"
WEIGHTS_PATH = BASE_DIR / "weights.txt"

FE_FUNCTION_MAP = {
    "avratio+": fe.AV_ratio_plus,
    "av_ratio_plus": fe.AV_ratio_plus,
    "avratio": fe.AV_ratio,
    "av_ratio": fe.AV_ratio,
    "pov_x": fe.Pow_x,
    "pow_x": fe.Pow_x,
    "wall_area_plus": fe.wall_area_plus,
}

COLUMN_ALIASES = {
    "W_max": "W max",
    "W_min": "W min",
    "L_max": "L max",
    "L_min": "L min",
    "H_max": "H max",
    "H_min": "H min",
    "A_sum_fac": "Asum fac",
    "A_max_fl": "A max fl",
    "P_Fl_b": "P FL b",
}

TRAIN_TO_LABEL_MAP = {
    "W max": "W_max",
    "W min": "W_min",
    "L max": "L_max",
    "L min": "L_min",
    "H max": "H_max",
    "H min": "H_min",
    "P FL b": "P_Fl_b",
    "P FL i": "P_Fl_i",
    "P FL t": "P_Fl_t",
    "P max ls": "P_max_ls",
    "P min ls": "P_min_ls",
    "P max cs": "P_max_cs",
    "P min cs": "P_min_cs",
    "A max fl": "A_max_fl",
    "A min fl": "A_min_fl",
    "A max ls": "A_max_ls",
    "A min ls": "A_min_ls",
    "A max cs": "A_max_cs",
    "A min cs": "A_min_cs",
    "A gf": "A_gf",
    "A roof": "A_roof",
    "Asum fac": "A_sum_fac",
}

COMFORT_FACTORS = {
    "ce": "Cooling Energy (CE)",
    "he": "Heating Energy (HE)",
    "le": "Lighting Energy (LE)",
    "df": "Daylight Factor (DF)",
    "lux": "Illuminance Factor (Lux)",
    "PMV": "Predicted Mean Vote (PMV)"
}

class DynamicNet(nn.Module):
    """Dinamikus neurális háló osztály a JSON súlystruktúra alapján."""

    def __init__(self, weights_dict: dict, target: str = ""):
        super().__init__()
        layer_indices = sorted(
            set(
                int(k.split(".")[1])
                for k in weights_dict.keys()
                if k.startswith("net.") and k.endswith(".weight")
            )
        )

        use_gelu = str(target).strip().lower() == "df"
        activation_cls = nn.GELU if use_gelu else nn.ReLU

        layers = []
        for i, idx in enumerate(layer_indices):
            weight_key = f"net.{idx}.weight"
            w_shape = np.array(weights_dict[weight_key]).shape
            out_features, in_features = int(w_shape[0]), int(w_shape[1])
            layers.append(nn.Linear(in_features, out_features))
            if i < len(layer_indices) - 1:
                layers.append(activation_cls())

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def format_label_html(raw_name: str) -> str:
    """Első betű nagybetű, az első '_' utáni rész alsó indexben."""
    text = str(raw_name).strip()
    if not text:
        return ""
    if "_" in text:
        head, tail = text.split("_", 1)
        head = head[0].upper() + head[1:] if head else ""
        return f"{head}<sub>{re.escape(tail)}</sub>"
    return text[0].upper() + text[1:]


def format_label_plain(raw_name: str) -> str:
    text = str(raw_name).strip()
    if not text:
        return ""
    return text[0].upper() + text[1:]


def read_csv_smart(csv_path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(csv_path, sep=";", encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(csv_path, sep=";", encoding="latin1")


@st.cache_data
def load_labels(csv_path: Path) -> list[dict]:
    df = read_csv_smart(csv_path)
    items: list[dict] = []
    for idx, row in df.iterrows():
        raw_name = str(row["Name"]).strip()
        desc = "" if pd.isna(row["Description"]) else str(row["Description"]).strip()
        pic = (
            f"{raw_name}.jpg"
            if pd.isna(row["Picture"]) or not str(row["Picture"]).strip()
            else str(row["Picture"]).strip()
        )
        items.append(
            {
                "key": f"{idx}_{raw_name}",
                "raw_name": raw_name,
                "html_label": format_label_html(raw_name),
                "plain_label": format_label_plain(raw_name),
                "description": desc,
                "picture": pic,
            }
        )
    return items


def extract_filenames_from_listing(txt_path: Path, extension: str) -> list[str]:
    pattern = re.compile(rf"([^\s]+\.{re.escape(extension.lstrip('.'))})", re.IGNORECASE)
    names: list[str] = []
    for line in txt_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        match = pattern.search(line)
        if match:
            names.append(match.group(1))
    return names


def parse_joblib_filename(filename: str) -> tuple[str, str]:
    stem = Path(filename).stem
    if "_" in stem:
        target, fe_key = stem.split("_", 1)
    else:
        target, fe_key = stem, "allraw"
    return target, fe_key


def build_fe_input_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    ordered_data = {}
    for train_col, label_col in TRAIN_TO_LABEL_MAP.items():
        if train_col in raw_df.columns:
            ordered_data[train_col] = raw_df[train_col].values
        elif label_col in raw_df.columns:
            ordered_data[train_col] = raw_df[label_col].values
        else:
            raise KeyError(f"Hiányzó bemeneti oszlop: '{label_col}' (cél: '{train_col}')")
    return pd.DataFrame(ordered_data, index=raw_df.index)


def apply_fe(fe_key: str, raw_df: pd.DataFrame) -> np.ndarray:
    key_norm = fe_key.strip().lower()
    if key_norm == "allraw":
        return raw_df.to_numpy(dtype=float)

    fe_func = FE_FUNCTION_MAP.get(key_norm)
    if fe_func is None:
        raise ValueError(f"Unknown feature engineering key: '{fe_key}'")

    transformed = fe_func(build_fe_input_df(raw_df))
    if isinstance(transformed, pd.DataFrame):
        num_df = transformed.select_dtypes(include=[np.number])
        return num_df.to_numpy(dtype=float)
    return np.asarray(transformed, dtype=float)


def load_json_net(json_path: Path, target: str = "") -> tuple[DynamicNet, dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        weights_dict = json.load(f)

    resolved_target = target or json_path.stem
    model = DynamicNet(weights_dict, target=resolved_target)
    state_dict = model.state_dict()
    for name in state_dict:
        if name in weights_dict:
            state_dict[name] = torch.tensor(weights_dict[name], dtype=torch.float32)
    model.load_state_dict(state_dict)
    model.eval()
    return model, weights_dict


def predict_json_net(model: DynamicNet, weights_dict: dict, x_raw_2d: np.ndarray) -> float:
    x_data = np.array(x_raw_2d, dtype=np.float32, copy=True)

    if "scaler_X_mean" in weights_dict:
        x_mean = np.array(weights_dict["scaler_X_mean"], dtype=np.float32)
        x_scale = np.array(weights_dict["scaler_X_scale"], dtype=np.float32)
        x_data = (x_data - x_mean) / x_scale
    elif "scaler_X_min" in weights_dict:
        x_min = np.array(weights_dict["scaler_X_min"], dtype=np.float32)
        x_max = np.array(weights_dict["scaler_X_max"], dtype=np.float32)
        x_data = (x_data - x_min) / (x_max - x_min)

    x_tensor = torch.tensor(x_data, dtype=torch.float32)
    with torch.no_grad():
        y_pred = model(x_tensor).squeeze().numpy()

    if np.ndim(y_pred) == 0:
        y_pred = np.array([float(y_pred)], dtype=np.float32)

    if "scaler_y_mean" in weights_dict:
        y_mean = np.array(weights_dict["scaler_y_mean"], dtype=np.float32)
        y_scale = np.array(weights_dict["scaler_y_scale"], dtype=np.float32)
        y_pred = (y_pred * y_scale) + y_mean
    elif "scaler_y_min" in weights_dict:
        y_min = np.array(weights_dict["scaler_y_min"], dtype=np.float32)
        y_max = np.array(weights_dict["scaler_y_max"], dtype=np.float32)
        y_pred = y_pred * (y_max - y_min) + y_min

    return float(np.asarray(y_pred).reshape(-1)[0])


@st.cache_resource
def load_all_models():
    joblib_files = extract_filenames_from_listing(JOBLIBS_PATH, "joblib")
    weight_files = extract_filenames_from_listing(WEIGHTS_PATH, "json")

    regr_models = []
    for fname in joblib_files:
        target, fe_key = parse_joblib_filename(fname)
        model = joblib.load(BASE_DIR / fname)
        regr_models.append(
            {
                "target": target,
                "fe_key": fe_key,
                "filename": fname,
                "model": model,
            }
        )

    nn_models = []
    for wname in weight_files:
        target = Path(wname).stem
        json_path = BASE_DIR / wname
        net_model, weights_dict = load_json_net(json_path, target=target)
        nn_models.append(
            {
                "target": target,
                "filename": wname,
                "model": net_model,
                "weights_dict": weights_dict,
            }
        )

    return regr_models, nn_models


@st.dialog("Parameter description")
def show_param_dialog(param: dict):
    st.markdown(f"### {param['html_label']}", unsafe_allow_html=True)
    img_path = BASE_DIR / param["picture"]
    if img_path.exists():
        st.image(str(img_path), use_container_width=True)
    else:
        st.info(f"Picture file: `{param['picture']}` (next to `.py` file).")
    st.write(param["description"])


@st.dialog("Predictions", width="large")
def show_results_dialog(regr_preds: list[dict], nn_preds: list[dict]):
#    decimals = st.radio(
#        "Tizedesjegyek száma",
#        options=[2, 3, 4],
#        index=2,
#        horizontal=True,
#    )
    decimals=4
    fmt = f"{{:.{decimals}f}}"

    st.markdown(
        """
        <span style="color: blue; font-size: 1.5rem; font-weight: 600;">
            ** Regression models' predictions (joblib) **
        </span>
        """, unsafe_allow_html=True,)
    r_cols = st.columns(max(1, len(regr_preds)))
    for col, item in zip(r_cols, regr_preds):
        col.metric(label=COMFORT_FACTORS.get(item["title"].split()[0]), value=fmt.format(item["value"]))

    st.divider()

    st.markdown(
        """
        <span style="color: blue; font-size: 1.5rem; font-weight: 600;">
            ** Neural networks' predictions (JSON / DynamicNet) **
        </span>
        """, unsafe_allow_html=True,)
    n_cols = st.columns(max(1, len(nn_preds)))
    for col, item in zip(n_cols, nn_preds):
        col.metric(label=COMFORT_FACTORS.get(item["title"]), value=fmt.format(item["value"]))

    st.divider()

#    df_res = pd.DataFrame(
#        {
#            "Modellcsoport": ["Regresszió"] * len(regr_preds) + ["Neurális háló"] * len(nn_preds),
#            "Comfort Factor": [r["target"] for r in regr_preds] + [n["target"] for n in nn_preds],
#            "Forrás / FE": [r["detail"] for r in regr_preds] + [n["detail"] for n in nn_preds],
#            "Predikció": [round(r["value"], decimals) for r in regr_preds]
#            + [round(n["value"], decimals) for n in nn_preds],
#        }
#    )
    df_res = pd.DataFrame(
        {
            "Comfort Factor": [r["target"] for r in regr_preds],
            "Source": [r["detail"] for r in regr_preds],
            "Regression": [round(r["value"], decimals) for r in regr_preds],
            "Network data": [n["detail"] for n in nn_preds],
            "Neural Network": [round(n["value"], decimals) for n in nn_preds]
#            "Modellcsoport": ["Regresszió"] * len(regr_preds) + ["Neurális háló"] * len(nn_preds),
#            "Forrás / FE": [r["detail"] for r in regr_preds] + [n["detail"] for n in nn_preds],
#            "Predikció": 
#            + ,
        }
    )
    st.dataframe(df_res, use_container_width=True, hide_index=True)


st.title("Shape-shifting Houses Comfort Factor Predictions")

params = load_labels(LABELS_PATH)
input_values: dict[str, int] = {}

st.markdown(
    """
    <style>
    [class*="st-key-info_"] button {
        border: none !important;
        background-color: transparent !important;
        box-shadow: none !important;
        padding: 0 4px !important;
        min-height: 28px !important;
        height: 28px !important;
    }
    [class*="st-key-info_"] button:hover {
        background-color: rgba(128, 128, 128, 0.12) !important;
    }

    [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"],
    [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] * {
        font-size: 1rem !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: bold;
    }
    
    .st-key-predlabel [data-testid="stMarkdownContainer"],
    .st-key-predlabel [data-testid="stMarkdownContainer"] * {
        font-family: "Courier New", monospace !important;
        font-size: 1.1rem !important;
        font-weight: bold;
        font-color: blue;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

cols = st.columns(4, gap="medium")
for idx, param in enumerate(params):
    with cols[idx % 4]:
        lbl_c, btn_c, inp_c = st.columns([0.18, 0.14, 0.38], vertical_alignment="center")
        with lbl_c:
            st.markdown(f"**{param['html_label']}**", unsafe_allow_html=True)
        with btn_c:
            if st.button("", key=f"info_{param['key']}", help=f"{param['plain_label']} description", icon=":material/info:"):
                show_param_dialog(param)
        with inp_c:
            input_values[param["raw_name"]] = st.number_input(
                label=param["plain_label"],
                min_value=0,
                max_value=999,
                value=0,
                step=1,
                format="%d",
                key=f"num_{param['key']}",
                label_visibility="collapsed",
            )

st.divider()

if st.button("Evaluate", type="primary", use_container_width=True):
    raw_df = pd.DataFrame([input_values], dtype=float)
    x_raw_2d = raw_df.to_numpy(dtype=float)

    try:
        regr_models, nn_models = load_all_models()

        regr_preds = []
        for item in regr_models:
            print(f"{item['target']} ({item['fe_key']})")
            x_feat = apply_fe(item["fe_key"], raw_df)
            if x_feat.ndim == 1:
                x_feat = x_feat.reshape(1, -1)
            pred_val = float(np.asarray(item["model"].predict(x_feat)).reshape(-1)[0])
            regr_preds.append(
                {
                    "title": f"{item['target']} ({item['fe_key']})",
                    "target": item["target"],
                    "detail": item["fe_key"],
                    "value": pred_val,
                }
            )

        nn_preds = []
        for item in nn_models:
            pred_val = predict_json_net(item["model"], item["weights_dict"], x_raw_2d)
            nn_preds.append(
                {
                    "title": item["target"],
                    "target": item["target"],
                    "detail": item["filename"],
                    "value": pred_val,
                }
            )

        show_results_dialog(regr_preds, nn_preds)

    except Exception as exc:
        st.error(f"Error during evaluation: {exc}")
