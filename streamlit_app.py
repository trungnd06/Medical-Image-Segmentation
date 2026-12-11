"""Demo Streamlit của nhóm 12: xem kết quả, so sánh mô hình và dự đoán ảnh mới.

Chạy ở thư mục gốc repo:
    python -m pip install -r requirements.txt
    python -m streamlit run streamlit_app.py

- Tab "Kết quả" và "So sánh" chỉ đọc results/final, results/SAM và data/: không cần GPU, không chạy mô hình.
- Tab "Dự đoán" nạp best.pt của run đã đánh giá ở bước 9 rồi chạy mô hình trên ảnh được chọn hoặc tải lên.
Bảng kết quả đã lưu dùng ngưỡng 0.5; tab dự đoán cho phép đổi ngưỡng để minh họa.
"""

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from packaging.version import Version
from PIL import Image

ROOT = Path(__file__).resolve().parent
LOCK_ID = json.loads((ROOT / 'configs/evaluation_lock.json').read_text(encoding='utf-8'))['lock_id']
FINAL = ROOT / 'results/final' / LOCK_ID
METRICS = ('dice', 'iou', 'precision', 'recall')
MODELS = {
    'M1': 'M1 · U-Net tự cài',
    'M2': 'M2 · U-Net–ResNet34 (ImageNet)',
    'M3': 'M3 · SegFormer-B0',
    'A1': 'A1 · U-Net–ResNet34 (encoder ngẫu nhiên)',
    'L1': 'L1 · ResNet34 + Dice loss',
    'L2': 'L2 · ResNet34 + Focal loss',
    'L3': 'L3 · ResNet34 + Tversky loss',
    'S1': 'S1 · SAM ViT-B, prompt điểm (oracle)',
    'S2': 'S2 · SAM ViT-B, prompt box (oracle)',
}
SAM_MODELS = ('S1', 'S2')
MULTI_SEED = ('M1', 'M2', 'M3')
SPLITS = {'test': 'Kvasir-SEG test (150 ảnh)', 'external': 'CVC-ClinicDB (612 ảnh, ngoài miền)'}
SIZE_GROUPS = ('small', 'medium', 'large')
COLORS = {'TP': np.array([40, 200, 90]), 'FP': np.array([255, 0, 200]), 'FN': np.array([30, 140, 255])}


# ---------- Đọc dữ liệu đã lưu ----------

def seeds_for(model):
    return (42, 43, 44) if model in MULTI_SEED else (42,)


def sam_directory():
    selection = json.loads((FINAL / 'sam_selection.json').read_text(encoding='utf-8'))
    return ROOT / selection['run_dir']


@st.cache_data(show_spinner=False)
def load_metrics(model, seed):
    """Metric từng ảnh và đường dẫn mask dự đoán của một run (hoặc một chiến lược SAM)."""
    if model in SAM_MODELS:
        directory = sam_directory()
        frame = pd.read_csv(directory / 'per_image_metrics.csv', encoding='utf-8-sig')
        frame = frame[(frame['strategy'] == model) & (frame['status'] == 'evaluated')]
        # CSV của SAM không có nhóm kích thước: lấy từ run CNN (cùng ảnh, cùng mask thật).
        sizes = pd.read_csv(FINAL / 'M1/seed42/per_image_metrics.csv', encoding='utf-8-sig')
        frame = frame.merge(sizes[['split', 'image_id', 'area_ratio', 'size_group']], on=['split', 'image_id'])
    else:
        directory = FINAL / model / f'seed{seed}'
        frame = pd.read_csv(directory / 'per_image_metrics.csv', encoding='utf-8-sig')
    frame['mask_file'] = [str(directory / path) for path in frame['mask_path']]
    return frame[['split', 'image_id', 'area_ratio', 'size_group', *METRICS, 'mask_file']].reset_index(drop=True)


def data_paths(image_id):
    """'Kvasir-SEG/abc.jpg' -> data/Kvasir-SEG/images/abc.jpg và data/Kvasir-SEG/masks/abc.jpg."""
    dataset, name = image_id.split('/', 1)
    return ROOT / 'data' / dataset / 'images' / name, ROOT / 'data' / dataset / 'masks' / name


@st.cache_data(show_spinner=False, max_entries=64)
def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'))


@st.cache_data(show_spinner=False, max_entries=256)
def read_binary(path):
    """Mask nhị phân: >127 là polyp, giống binarize_mask của repo."""
    with Image.open(path) as image:
        return np.asarray(image.convert('L')) > 127


# ---------- Hiển thị ----------

def tint(image, region, color, alpha):
    result = image.copy()
    result[region] = (image[region] * (1 - alpha) + color * alpha).astype(np.uint8)
    return result


def error_overlay(image, prediction, truth, alpha):
    """TP xanh lá, FP hồng (đoán dư), FN xanh dương (bỏ sót)."""
    result = image.copy()
    for label, region in (('TP', prediction & truth), ('FP', prediction & ~truth), ('FN', ~prediction & truth)):
        result = tint(result, region, COLORS[label], alpha)
    return result


def scores(prediction, truth):
    """Cùng quy ước với src/metrics.binary_metrics: cả hai rỗng -> Dice/IoU = 1, P/R không xác định -> 0."""
    tp = int((prediction & truth).sum())
    predicted, actual = int(prediction.sum()), int(truth.sum())
    total, union = predicted + actual, predicted + actual - tp
    return {'dice': 1.0 if total == 0 else 2 * tp / total, 'iou': 1.0 if union == 0 else tp / union,
            'precision': tp / max(predicted, 1), 'recall': tp / max(actual, 1)}


def fit(mask, shape):
    """Đề phòng mask lệch kích thước ảnh gốc (không xảy ra với kết quả bước 9)."""
    if mask.shape == shape:
        return mask
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(shape[::-1], Image.NEAREST)) > 127


def legend():
    st.caption('🟩 TP: đúng là polyp · 🟪 FP: đoán dư · 🟦 FN: bỏ sót')


def summary_row(frame):
    columns = st.columns(5)
    for column, name in zip(columns, METRICS):
        column.metric(name.capitalize(), f'{frame[name].mean():.4f}')
    columns[4].metric('Ảnh Dice < 0.5', f'{int((frame["dice"] < 0.5).sum())}/{len(frame)}')


def model_picker(key, models=tuple(MODELS)):
    model = st.selectbox('Mô hình', models, format_func=MODELS.get, key=f'{key}_model')
    if model in SAM_MODELS:
        return model, None
    seed = st.selectbox('Seed', seeds_for(model), key=f'{key}_seed')
    return model, seed


# ---------- Tab 1: kết quả từng ảnh ----------

def results_tab():
    left, middle, right = st.columns(3)
    with left:
        model, seed = model_picker('results')
    with middle:
        split = st.selectbox('Tập đánh giá', tuple(SPLITS), format_func=SPLITS.get, key='results_split')
    with right:
        alpha = st.slider('Độ đậm overlay', 0.2, 1.0, 0.6, 0.05, key='results_alpha')

    frame = load_metrics(model, seed)
    frame = frame[frame['split'] == split]
    st.markdown(f'**{MODELS[model]}**' + (f' · seed {seed}' if seed else '') + f' · {SPLITS[split]}')
    summary_row(frame)

    with st.expander('Lọc ảnh', expanded=True):
        a, b, c, d = st.columns(4)
        low, high = a.slider('Khoảng Dice', 0.0, 1.0, (0.0, 1.0), 0.01, key='results_range')
        groups = b.multiselect('Kích thước polyp', SIZE_GROUPS, default=list(SIZE_GROUPS), key='results_size')
        order = c.selectbox('Sắp xếp', ('Dice thấp → cao', 'Dice cao → thấp', 'Tên ảnh'), key='results_order')
        search = d.text_input('Tìm tên ảnh', key='results_search')
    view = frame[frame['dice'].between(low, high) & frame['size_group'].isin(groups)
                 & frame['image_id'].str.contains(search, case=False, regex=False)]
    if order == 'Tên ảnh':
        view = view.sort_values('image_id')
    else:
        view = view.sort_values('dice', ascending=order.startswith('Dice thấp'))
    if view.empty:
        st.info('Không có ảnh nào thỏa bộ lọc.')
        return

    labels = {row.image_id: f'{row.image_id} · Dice {row.dice:.3f} · {row.size_group}' for row in view.itertuples()}
    image_id = st.selectbox(f'Chọn ảnh ({len(view)} ảnh sau lọc)', list(labels), format_func=labels.get,
                            key='results_image')
    row = view[view['image_id'] == image_id].iloc[0]
    image_path, truth_path = data_paths(image_id)
    image, truth = read_rgb(image_path), read_binary(truth_path)
    prediction = fit(read_binary(row['mask_file']), truth.shape)
    st.markdown(' · '.join(f'{name.capitalize()} **{row[name]:.4f}**' for name in METRICS)
                + f' · diện tích polyp {row["area_ratio"]:.1%}')
    panels = (('Ảnh gốc', image), ('Mask thật', tint(image, truth, COLORS['TP'], alpha)),
              ('Dự đoán (TP/FP/FN)', error_overlay(image, prediction, truth, alpha)))
    for column, (title, panel) in zip(st.columns(3), panels):
        column.image(panel, caption=title, width='stretch')
    legend()

    if st.checkbox('Xem nhiều ảnh cùng lúc', key='results_gallery'):
        limit = st.number_input('Số ảnh tối đa', 1, len(view), min(9, len(view)), key='results_limit')
        columns = st.columns(3)
        for index, item in enumerate(view.head(int(limit)).itertuples()):
            image_path, truth_path = data_paths(item.image_id)
            image, truth = read_rgb(image_path), read_binary(truth_path)
            prediction = fit(read_binary(item.mask_file), truth.shape)
            columns[index % 3].image(error_overlay(image, prediction, truth, alpha), width='stretch',
                                     caption=f'{Path(item.image_id).name} · Dice {item.dice:.3f}')
    with st.expander('Bảng metric từng ảnh'):
        st.dataframe(view[['image_id', 'size_group', 'area_ratio', *METRICS]], hide_index=True, width='stretch')


# ---------- Tab 2: so sánh nhiều mô hình trên cùng một ảnh ----------

def compare_tab():
    a, b, c = st.columns(3)
    split = a.selectbox('Tập đánh giá', tuple(SPLITS), format_func=SPLITS.get, key='compare_split')
    seed = b.selectbox('Seed cho M1/M2/M3', (42, 43, 44), key='compare_seed')
    alpha = c.slider('Độ đậm overlay', 0.2, 1.0, 0.6, 0.05, key='compare_alpha')
    models = st.multiselect('Mô hình cần so sánh', tuple(MODELS), default=['M1', 'M2', 'M3', 'S2'],
                            format_func=MODELS.get, key='compare_models')
    if not models:
        st.info('Chọn ít nhất một mô hình.')
        return
    st.caption('A1, L1–L3 chỉ có seed 42; SAM không phụ thuộc seed.')

    frames = {}
    for model in models:
        run_seed = None if model in SAM_MODELS else (seed if model in MULTI_SEED else 42)
        frame = load_metrics(model, run_seed)
        frames[model] = frame[frame['split'] == split].set_index('image_id')
    table = pd.DataFrame({model: frame['dice'] for model, frame in frames.items()}).dropna()

    st.dataframe(pd.DataFrame({MODELS[m]: [table[m].mean()] for m in models}, index=['Dice trung bình']),
                 width='stretch')
    order = st.radio('Sắp xếp ảnh theo', ('Chênh lệch Dice giữa các mô hình (lớn nhất trước)',
                                           'Dice trung bình (thấp nhất trước)', 'Tên ảnh'),
                     horizontal=True, key='compare_order')
    if order.startswith('Chênh lệch'):
        ranking = (table.max(axis=1) - table.min(axis=1)).sort_values(ascending=False)
    elif order.startswith('Dice trung bình'):
        ranking = table.mean(axis=1).sort_values()
    else:
        ranking = table.mean(axis=1).sort_index()
    labels = {image_id: f'{image_id} · ' + ' · '.join(f'{m} {table.at[image_id, m]:.2f}' for m in models)
              for image_id in ranking.index}
    image_id = st.selectbox('Chọn ảnh', list(labels), format_func=labels.get, key='compare_image')

    image_path, truth_path = data_paths(image_id)
    image, truth = read_rgb(image_path), read_binary(truth_path)
    panels = [('Ảnh gốc', image), ('Mask thật', tint(image, truth, COLORS['TP'], alpha))]
    for model in models:
        prediction = fit(read_binary(frames[model].at[image_id, 'mask_file']), truth.shape)
        panels.append((f'{MODELS[model]} · Dice {table.at[image_id, model]:.3f}',
                       error_overlay(image, prediction, truth, alpha)))
    for start in range(0, len(panels), 3):
        for column, (title, panel) in zip(st.columns(3), panels[start:start + 3]):
            column.image(panel, caption=title, width='stretch')
    legend()


# ---------- Tab 3: chạy mô hình trên ảnh được chọn hoặc tải lên ----------

@st.cache_resource(show_spinner='Đang nạp checkpoint...')
def load_model(model, seed):
    """Nạp đúng best.pt đã đánh giá ở bước 9 (kiểm tra SHA-256), dùng hàm nạp của src/inference.py."""
    from src.datasets.common import file_sha256
    from src.inference import _load_prediction_model
    from src.training import select_device

    metadata = json.loads((FINAL / model / f'seed{seed}' / 'metadata.json').read_text(encoding='utf-8'))
    checkpoint = ROOT / metadata['run_dir'] / 'best.pt'
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Không thấy {checkpoint.relative_to(ROOT)}. Tải gói weights từ GitHub Release '
                                'và giải nén vào thư mục gốc repo.')
    if file_sha256(checkpoint) != metadata['checkpoint_sha256']:
        raise ValueError('best.pt khác checkpoint đã đánh giá ở bước 9.')
    device = select_device('auto')
    network, config, epoch = _load_prediction_model(checkpoint, device)
    return network, config, epoch, str(device)


def predict_probability(network, config, device, image):
    """Letterbox -> forward -> bỏ padding, resize về kích thước gốc -> sigmoid (như bước 9)."""
    import torch
    from src.datasets.transforms import SegmentationTransform
    from src.metrics import restore_original_logits

    data = config['data']
    transform = SegmentationTransform(size=tuple(data['image_size']), training=False,
        mask_threshold=data['mask_threshold'], mean=data['mean'], std=data['std'],
        resize_mode=data['resize_mode'], image_pad_value=data['image_pad_value'])
    sample = transform.apply(image, Image.new('L', image.size, 0))  # mask giả, mô hình không dùng nhãn
    with torch.inference_mode():
        logits = network(sample['image'].unsqueeze(0).to(device))
        restored = restore_original_logits(logits, [sample['geometry']])[0]
    return restored.sigmoid()[0, 0].cpu().numpy()


def heatmap(probability):
    import matplotlib
    return (matplotlib.colormaps['magma'](probability)[..., :3] * 255).astype(np.uint8)


def predict_tab():
    a, b = st.columns(2)
    with a:
        model, seed = model_picker('predict', tuple(m for m in MODELS if m not in SAM_MODELS))
    with b:
        source = st.radio('Nguồn ảnh', ('Ảnh trong tập đánh giá (có mask thật)', 'Tải ảnh lên'), key='predict_source')
        threshold = st.slider('Ngưỡng', 0.05, 0.95, 0.5, 0.05, key='predict_threshold')
    st.caption('Bảng kết quả chính dùng ngưỡng 0.5. Kéo ngưỡng chỉ để minh họa xác suất đầu ra, '
               'không phải cách chọn ngưỡng của bài.')

    truth, step9_dice = None, None
    if source.startswith('Ảnh trong'):
        split = st.selectbox('Tập', tuple(SPLITS), format_func=SPLITS.get, key='predict_split')
        frame = load_metrics(model, seed)
        frame = frame[frame['split'] == split].sort_values('image_id')
        image_id = st.selectbox('Ảnh', frame['image_id'], key='predict_image')
        image_path, truth_path = data_paths(image_id)
        image = Image.fromarray(read_rgb(image_path))
        truth = read_binary(truth_path)
        step9_dice = float(frame.loc[frame['image_id'] == image_id, 'dice'].iloc[0])
        image_key = image_id
    else:
        upload = st.file_uploader('Ảnh nội soi RGB', type=['jpg', 'jpeg', 'png', 'bmp', 'tif', 'tiff'])
        if upload is None:
            st.info('Tải một ảnh lên để chạy mô hình.')
            return
        raw = upload.getvalue()
        image = Image.open(io.BytesIO(raw)).convert('RGB')
        image_key = f'upload:{upload.name}:{len(raw)}'

    key = (model, seed, image_key)
    if st.button('Chạy mô hình', type='primary', key='predict_run'):
        try:
            network, config, epoch, device = load_model(model, seed)
        except (FileNotFoundError, ValueError, ImportError, OSError) as error:
            st.error(str(error))
            return
        with st.spinner(f'Đang dự đoán trên {device}...'):
            st.session_state['prediction'] = {'key': key, 'probability': predict_probability(network, config, device, image),
                                              'epoch': epoch, 'device': device}
    result = st.session_state.get('prediction')
    if not result or result['key'] != key:
        st.info('Bấm "Chạy mô hình" để dự đoán. Kết quả được giữ lại khi kéo ngưỡng.')
        st.image(image, caption='Ảnh đầu vào', width=480)
        return

    probability = result['probability']
    prediction = probability >= threshold
    pixels = np.asarray(image)
    st.caption(f'{MODELS[model]} · seed {seed} · epoch được chọn {result["epoch"]} · {result["device"]} · '
               f'polyp dự đoán chiếm {prediction.mean():.1%} ảnh')
    panels = [('Ảnh gốc', pixels), ('Xác suất polyp (sáng = cao)', heatmap(probability))]
    if truth is None:
        panels.append((f'Mask dự đoán, ngưỡng {threshold:.2f}', tint(pixels, prediction, COLORS['TP'], 0.5)))
    else:
        panels.append((f'TP/FP/FN, ngưỡng {threshold:.2f}', error_overlay(pixels, prediction, truth, 0.6)))
    for column, (title, panel) in zip(st.columns(3), panels):
        column.image(panel, caption=title, width='stretch')
    if truth is not None:
        legend()
        values = scores(prediction, truth)
        st.markdown(' · '.join(f'{name.capitalize()} **{values[name]:.4f}**' for name in METRICS)
                    + f' · Dice đã lưu ở bước 9 (ngưỡng 0.5): **{step9_dice:.4f}**')
    buffer = io.BytesIO()
    Image.fromarray(prediction.astype(np.uint8) * 255).save(buffer, format='PNG')
    st.download_button('Tải mask (PNG)', buffer.getvalue(), file_name='mask.png', mime='image/png')


# ---------- Trang chính ----------

st.set_page_config(page_title='Nhóm 12 · Phân đoạn polyp', layout='wide')
if Version(st.__version__) < Version('1.52.2'):
    st.error('Streamlit đang dùng quá cũ cho giao diện này. Trong môi trường của dự án, chạy '
             '`python -m pip install -r requirements.txt`, rồi mở lại bằng '
             '`python -m streamlit run streamlit_app.py`.')
    st.stop()
st.title('Phân đoạn polyp: CNN và Transformer')
st.caption(f'Đề tài 02 · Nhóm 12 · kết quả bước 9, protocol {LOCK_ID[:12]} · '
           'metric là trung bình theo ảnh ở ngưỡng 0.5 · chỉ phục vụ học phần, chưa thẩm định lâm sàng')
if not FINAL.is_dir():
    st.error('Chưa có results/final. Tải results.zip từ GitHub Release và giải nén vào thư mục gốc repo.')
    st.stop()

tab_results, tab_compare, tab_predict = st.tabs(['Kết quả từng ảnh', 'So sánh mô hình', 'Dự đoán'])
with tab_results:
    results_tab()
with tab_compare:
    compare_tab()
with tab_predict:
    predict_tab()
