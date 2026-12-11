<a id="top"></a>

<div align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/hero.svg">
    <img src="docs/assets/hero.gif" alt="Medical Image Segmentation — banner với hiệu ứng quét vùng phân đoạn; U-Net, SegFormer và SAM; nhóm 12, học phần AIT3001 4" width="100%">
  </picture>
  <br><br>
  <img src="docs/assets/stack.svg" alt="Python 3.10/3.12 · PyTorch 2.9.1 · 13 lượt train · báo cáo ACL" width="720">
  <br><br>
  <strong>Phân đoạn polyp nội soi, từ ảnh RGB đến mask ở kích thước gốc.</strong>
  <p>Đối chiếu CNN/Transformer, pretraining, hàm loss và SAM với oracle prompt.</p>
  <p>
    <a href="slide+report/Nhom12_DeTai02.pdf"><strong>📄 Báo cáo PDF</strong></a> ·
    <a href="slide+report/Nhom12_DeTai02_Slides.pdf"><strong>📽️ Slide</strong></a> ·
    <a href="notebooks/09_final_evaluation.ipynb"><strong>📓 Kết quả thực nghiệm</strong></a> ·
    <a href="https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/tag/step09-artifacts-20261201"><strong>📦 Weights &amp; logs</strong></a>
  </p>
  <p>
    <a href="#results">Kết quả</a> · <a href="#quickstart">Chạy nhanh</a> ·
    <a href="#notebooks">Notebook</a> · <a href="#artifacts">Tải kết quả</a> ·
    <a href="#structure">Cấu trúc</a> · <a href="#team">Nhóm thực hiện</a>
  </p>
</div>

---

| Dữ liệu | Thực nghiệm | Đánh giá |
| :---: | :---: | :---: |
| **1.000** ảnh Kvasir-SEG + **612** ảnh ClinicDB | **7** cấu hình train · **13** lượt · **2** prompt SAM | Dice & IoU ở ảnh gốc · test nội bộ & external |

## 🩺 Minh họa phân đoạn

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/segmentation-demo.png">
  <img src="docs/assets/segmentation-demo.gif" alt="Ảnh nội soi, mask dự đoán của U-Net M1 và overlay vùng polyp từ kết quả test đã lưu" width="100%">
</picture>

*M1, seed 42, một ảnh test thuận lợi được chọn theo quy tắc trong báo cáo. Hiệu ứng nhấn mạnh các bước hiển thị, không biểu diễn tốc độ suy luận. [Xem ảnh tĩnh](docs/assets/segmentation-demo.png).*

<details>
<summary><strong>Xem cả trường hợp tốt và khó trên hai nguồn dữ liệu</strong></summary>

![Ảnh RGB, ground truth và mask M1/M2/M3 trên ca Dice thấp/cao của test và ClinicDB](docs/assets/examples.png)

Mỗi tập chọn ảnh có Dice trung bình M1/M2/M3 thấp nhất và cao nhất ở seed 42; hòa xử lý theo ID. Hình dùng mask đã lưu. Quy tắc và ID nằm trong [nguồn hình minh họa](docs/assets/examples-provenance.json).

</details>

<a id="results"></a>

## 📊 Kết quả chính

<details>
<summary><strong>🧪 Quy ước mã thí nghiệm và số seed</strong></summary>

Các mã dưới đây định danh cấu hình thí nghiệm của nhóm. L1/L2/L3 dùng cùng kiến trúc và khởi tạo như M2, chỉ thay hàm loss.

| Mã | Cấu hình | Loss | Seed |
| --- | --- | --- | --- |
| **M1** | U-Net tự cài, khởi tạo ngẫu nhiên | BCE + Dice | 42, 43, 44 |
| **M2** | U-Net–ResNet34, encoder ImageNet | BCE + Dice | 42, 43, 44 |
| **M3** | SegFormer-B0, encoder MiT-B0 ImageNet | BCE + Dice | 42, 43, 44 |
| **A1** | U-Net–ResNet34, encoder ngẫu nhiên | BCE + Dice | 42 |
| **L1** | Cùng mô hình và khởi tạo như M2 | Dice | 42 |
| **L2** | Cùng mô hình và khởi tạo như M2 | Binary Focal | 42 |
| **L3** | Cùng mô hình và khởi tạo như M2 | Tversky | 42 |

**Seed** điều khiển các yếu tố ngẫu nhiên như khởi tạo trọng số, thứ tự batch và augmentation. Mỗi seed là một lượt train đầy đủ trên **cùng split 700/150/150**, không chia lại dữ liệu.

M1/M2/M3 là so sánh chính nên được lặp ba seed, báo cáo **trung bình ± độ lệch chuẩn mẫu** để mô tả biến thiên giữa các lượt train. A1 và các loss chạy một seed theo ngân sách tính toán; kết luận về pretraining/loss vì vậy giới hạn ở seed 42. Đối chứng A1–M2 và L1/L2/L3–M2 đều dùng **M2 seed 42**, không dùng trung bình ba seed của M2. Tổng cộng **13 lượt train**; ba seed trên một split không phải cross-validation.

</details>

![Dice trung bình và độ lệch chuẩn giữa ba seed của M1/M2/M3 trên Kvasir test và CVC-ClinicDB](docs/assets/results.png)

| Mô hình | Kvasir test · Dice / IoU | ClinicDB · Dice / IoU |
| --- | --- | --- |
| M1 · U-Net tự cài | 0.7858 ± 0.0134 / 0.6939 ± 0.0153 | 0.6210 ± 0.0255 / 0.5224 ± 0.0297 |
| M2 · U-Net–ResNet34 ImageNet | 0.8823 ± 0.0059 / 0.8247 ± 0.0083 | 0.7677 ± 0.0472 / 0.6729 ± 0.0620 |
| **M3 · SegFormer-B0 ImageNet** | **0.8923 ± 0.0041 / 0.8311 ± 0.0064** | **0.8432 ± 0.0052 / 0.7617 ± 0.0065** |

Mean ± std mẫu giữa **seed 42/43/44**; cùng **150 ảnh test** và **612 ảnh ClinicDB** mỗi seed. Checkpoint chọn bằng validation Dice. Kết quả thuộc các cấu hình đã thử, chưa tách riêng tác động của attention.

<details>
<summary><strong>Đối chứng pretraining, loss và SAM</strong></summary>

**Pretraining & loss — seed chung 42.** A1 giữ kiến trúc M2 nhưng encoder ngẫu nhiên; L1/L2/L3 giữ khởi tạo M2 và thay loss.

| Cấu hình | Loss | Test Dice | ClinicDB Dice |
| --- | --- | ---: | ---: |
| A1 · ResNet34 ngẫu nhiên | BCE + Dice | 0.8443 | 0.6963 |
| M2 · ResNet34 ImageNet | BCE + Dice | 0.8890 | 0.8152 |
| L1 | Dice | 0.8894 | 0.7777 |
| L2 | Binary Focal | 0.8659 | 0.7302 |
| L3 | Tversky | 0.8826 | 0.7020 |

Không so bảng một seed này với trung bình ba seed ở bảng kiến trúc. Trên ClinicDB, Tversky tăng recall nhưng giảm precision; đọc đủ Dice/IoU/Precision/Recall trong [notebook 09](notebooks/09_final_evaluation.ipynb).

**SAM ViT-B đóng băng — oracle prompt từ nhãn thật, báo cáo riêng.**

| Prompt | Test Dice / IoU | ClinicDB Dice / IoU |
| --- | --- | --- |
| S1 · một điểm foreground | 0.5068 / 0.4263 | 0.4467 / 0.3691 |
| S2 · box sát nhãn | 0.8475 / 0.7798 | 0.8968 / 0.8326 |

Không fine-tune trên hai tập; chọn mask bằng điểm chất lượng SAM dự đoán. Do nhận thông tin oracle, không xếp hạng trực tiếp với mô hình phân đoạn tự động.

</details>

<details>
<summary><strong>Quy trình dữ liệu và điều kiện so sánh</strong></summary>

| Thành phần | Thiết lập |
| --- | --- |
| Split cố định | Kvasir **700 train / 150 validation / 150 test**; ClinicDB **612 external** |
| Ảnh/mask | Letterbox **256 × 256**, padding giữa khung; ảnh bilinear, mask nearest-neighbor; pixel >127 thành polyp |
| Augmentation | Chỉ train: lật ngang/dọc p=0.5, xoay bội 90°, đồng bộ ảnh–mask; normalization ImageNet |
| Train | Adam, LR 1e-4, batch 8, tối đa 200 epoch; BCE + Dice cho M1/M2/M3/A1 |
| Scheduler / dừng sớm | Validation Dice; factor 0.5, patience 5, min LR 1e-6; early stopping patience 20 |
| Đánh giá | Bỏ padding → logits về ảnh gốc → sigmoid ≥0.5; Dice/IoU tính từng ảnh rồi trung bình |

`valid_mask` loại padding khỏi loss/metric đầu vào. Nhãn và dự đoán cùng rỗng cho Dice/IoU=1; chỉ một mask rỗng cho 0. SAM dùng preprocessing riêng cạnh dài 1024, logits >0 và mask ở ảnh gốc; GT rỗng được ghi không áp dụng.

Mọi mô hình dùng cùng [`splits/`](splits/), không tự chia lại mỗi lần train. Test/external không chọn loss, epoch hoặc threshold. Mốc nhóm diện tích **7.66% / 16.42%** lấy từ train. Rà ảnh không chứng minh độc lập theo bệnh nhân; ClinicDB còn cặp gần trùng chưa rà tay. A1/loss chỉ một seed, SAM có oracle prompt. Chi tiết và giới hạn trong [báo cáo](slide+report/Nhom12_DeTai02.pdf).

```mermaid
flowchart LR
    K["Kvasir-SEG · 1.000 ảnh"] --> S["Split cố định"]
    S --> T["Train · 700"]
    S --> V["Validation · 150"]
    T --> M["Huấn luyện M1 / M2 / M3"]
    M --> B["Checkpoint theo validation Dice"]
    V --> B
    S --> X["Test · 150"]
    C["ClinicDB · 612 external"] --> E["Dice / IoU ở ảnh gốc"]
    X --> E
    B --> E
```

</details>

<a id="quickstart"></a>

## 🚀 Chạy nhanh

**1 · Clone và chọn Python 3.10 hoặc 3.12.** Dùng môi trường đã có hoặc tạo mới:

```powershell
git clone https://github.com/trungnd06/Medical-Image-Segmentation.git
cd Medical-Image-Segmentation
conda create -n medical-seg python=3.12 -y
conda activate medical-seg
```

**2 · Chọn một bản PyTorch rồi cài thư viện.**

<details>
<summary><strong>NVIDIA · driver tương thích CUDA 12.6</strong></summary>

```powershell
python -m pip install torch==2.9.1+cu126 torchvision==0.24.1+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

</details>

<details>
<summary><strong>CPU · máy không có GPU NVIDIA</strong></summary>

```powershell
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

</details>

`requirements.txt` là môi trường chung cho notebook 01–09, gồm chuẩn bị dữ liệu, huấn luyện và SAM chính thức; cần Git trong PATH để cài SDK SAM. Cài `torch` và `torchvision` từ cùng nguồn CPU/CUDA trước khi cài requirements. **Pillow 12.0.0** được cố định theo hồ sơ hash ảnh; restart kernel sau khi đổi thư viện. [Các bản PyTorch chính thức](https://pytorch.org/get-started/previous-versions/#v291).

**3 · Chuẩn bị dữ liệu và mở notebook.**

```powershell
python -m scripts.prepare_data --project-root . --download
python -m jupyterlab
```

Đã có dữ liệu: bỏ `--download`. Chọn đúng kernel rồi theo thứ tự bên dưới. Nguồn/checksum lưu trong `data/dataset_manifest.json`; split đã chốt được giữ nguyên.

<a id="notebooks"></a>

## 📓 Lộ trình notebook

| Bước | Notebook | Nội dung |
| --- | --- | --- |
| 01 | [Tải dữ liệu](notebooks/01_download_data.ipynb) | Nguồn, checksum và ảnh–mask mẫu |
| 02 | [Chuẩn bị dữ liệu](notebooks/02_prepare_data.ipynb) | Thống kê, gần trùng và split cố định |
| 03 | [Data pipeline](notebooks/03_data_pipeline.ipynb) | Letterbox, augmentation, batch và metric |
| 04 | [U-Net baseline](notebooks/04_train_unet.ipynb) | M1 tự cài, learning curves và overlay |
| 05 | [Pretrained U-Net](notebooks/05_train_pretrained_unet.ipynb) | M2/A1, đối chứng khởi tạo |
| 06 | [SegFormer](notebooks/06_train_segformer.ipynb) | M3 và so sánh CNN/Transformer |
| 07 | [Loss ablation](notebooks/07_loss_ablation.ipynb) | Dice, Focal, Tversky và đánh đổi P/R |
| 08 | [SAM zero-shot](notebooks/08_sam_zero_shot.ipynb) | S1/S2 với oracle điểm/box trên validation |
| 09 | [Đánh giá cuối](notebooks/09_final_evaluation.ipynb) | 13 lượt, test/ClinicDB và phân tích lỗi |

Notebook gọi module trong `src/`. Sau khi mở notebook hoặc restart kernel, chạy phần môi trường/thiết lập ở đầu trước, rồi các cell cần dùng theo thứ tự. Đường dẫn repo được xác định trong phần thiết lập, không lặp lại ở mỗi cell. 04–07 trình bày **validation seed 42**, 08 trình bày SAM đóng băng; kết quả cuối ở 09. Các bảng validation mặc định dùng đúng run tham chiếu trong `configs/evaluation_lock.json`, không tự chuyển sang seed 43–44 hoặc run mới hơn. Cell train/suy luận mặc định tắt; mỗi lời gọi train tạo run mới. Để xem lại, chạy cell đọc kết quả sau khi khôi phục [bộ Release](#artifacts).

<details>
<summary><strong>Các lệnh terminal thay cho notebook</strong></summary>

```powershell
# Kiểm tra dữ liệu đã có và pipeline đầu vào
python -m scripts.prepare_data --project-root .
python -m scripts.preview_data --project-root .

# Train full các kiến trúc và đối chứng
python -m scripts.train --config configs/unet.yaml --mode full --quiet
python -m scripts.train --config configs/pretrained_unet.yaml --mode full --quiet
python -m scripts.train --config configs/pretrained_unet_random.yaml --mode full --quiet
python -m scripts.train --config configs/segformer.yaml --mode full --quiet
python -m scripts.train --config configs/loss_dice.yaml --mode full --quiet
python -m scripts.train --config configs/loss_focal.yaml --mode full --quiet
python -m scripts.train --config configs/loss_tversky.yaml --mode full --quiet

# SAM validation
python -m scripts.evaluate_sam --download-only
python -m scripts.evaluate_sam --splits val --device auto

# Bước 9: xác minh lock, kiểm tra run và bổ sung seed còn thiếu
python -m scripts.evaluate lock
python -m scripts.evaluate plan
python -m scripts.evaluate train-missing --models M1
python -m scripts.evaluate train-missing --models M2
python -m scripts.evaluate train-missing --models M3

# Suy luận cuối và tạo bảng/hình
python -m scripts.evaluate evaluate
python -m scripts.evaluate sam
python -m scripts.evaluate report
```

Các run chính hiện đã đủ; không cần train/suy luận lại chỉ để xem bảng/hình. Lock giữ cấu hình, source hash, split và checkpoint; không ghi đè sau khi xem test. `evaluate --models M1` giới hạn kiến trúc. `--mode smoke --samples 8 --epochs 1` là chẩn đoán tùy chọn; CLI chưa hỗ trợ resume.

Chọn run hiển thị bằng `M1_RUN_DIR`, `M2_RUN_DIR`, `A1_RUN_DIR`, `M3_RUN_DIR`, `L1_RUN_DIR`… hoặc `RUN_DIRS` trong notebook. Chỉ dùng run full hoàn tất, cùng checksum split; nếu chọn run khác, cập nhật nhận xét tương ứng. Notebook 01 có thể xác minh nguồn qua mạng ngay cả khi đã có dữ liệu; thay đổi thiết lập sau khi xem test phải được ghi là thí nghiệm mới.

</details>

## 🖼️ Demo ảnh mới

Giải nén [weights M1](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/weights-M1.zip), rồi chạy từ gốc repo:

```powershell
python -m scripts.predict --image data/Kvasir-SEG/images/cju5i5oh2efg60987ez6cpf72.jpg --checkpoint results/M1/20261127T132547Z_full_seed42_b22d2d/best.pt --device auto
```

Thay `--image` bằng ảnh RGB bất kỳ; không cần nhãn thật. Đầu ra ở `results/predictions/<run_mới>/`: **mask.png**, **overlay.png** cùng kích thước gốc và **metadata.json** có hash/epoch/geometry. `--device cpu` dùng khi không có CUDA; `--checkpoint` nhận M1/M2/M3/A1/L1/L2/L3, không tải lại encoder. Xác minh trước bằng `--checkpoint-sha256 <checksum>` nếu cần. Demo phục vụ học phần, chưa thẩm định lâm sàng.

**Giao diện Streamlit:** trong môi trường đã cài `requirements.txt`, chạy từ gốc repo:

```powershell
python -m streamlit run streamlit_app.py
```

Hai tab **Kết quả từng ảnh** và **So sánh mô hình** đọc metric/mask đã lưu, không chạy mô hình. Cần dữ liệu ảnh/mask trong `data/` và kết quả bước 9: giải nén `results.zip` từ Release để khôi phục `results/final/` và `results/SAM/`. Tab **Dự đoán** cần thêm gói weights của mô hình được chọn; nhận ảnh có sẵn hoặc ảnh tải lên và không train lại. Thay ngưỡng trong giao diện chỉ để minh họa, không cập nhật bảng kết quả chính. Dùng `python -m streamlit` để chạy bằng đúng môi trường Python đang kích hoạt.

<a id="artifacts"></a>

## 📦 Checkpoint, kết quả và TensorBoard

Weights, log và kết quả đã công bố được giữ tại Release của repo gốc; các liên kết tải bên dưới vẫn sử dụng nguồn này.

**[Mở GitHub Release →](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/tag/step09-artifacts-20261201)** · protocol `42d4e631582c` · tải công khai không cần đăng nhập.

| Gói | Nội dung |
| --- | --- |
| [M1](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/weights-M1.zip) · [M2](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/weights-M2.zip) · [M3](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/weights-M3.zip) | `best.pt` nguyên bản, mỗi kiến trúc seed 42/43/44 |
| [A1 & loss](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/weights-ablations.zip) | A1/L1/L2/L3, seed 42 |
| [Kết quả](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/results.zip) | Config, metadata, CSV, mask gốc, bảng/hình và SAM validation/final |
| [TensorBoard](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/tensorboard.zip) | Đủ 13 log và hồ sơ checksum |
| [Manifest](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/artifact_manifest.json) · [SHA-256](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/SHA256SUMS.txt) | Danh sách run và checksum từng tệp/gói |
| [Source snapshot](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/source-snapshot.zip) | Source lúc đóng gói bước 9, trước báo cáo và README mới |

Xem bảng/hình đã xuất và log: lấy `results.zip`, `tensorboard.zip`. Tái tạo bảng/hình từ kết quả đã lưu cần thêm dữ liệu gốc; suy luận lại cần thêm weights. Gói giữ đường dẫn từ gốc repo, không thêm thư mục bao ngoài. Dữ liệu gốc, `last.pt`, run smoke và SAM weights chính thức không nằm trong các ZIP này.

<a id="tensorboard"></a>

### 📈 Mở lại biểu đồ TensorBoard

Kích hoạt môi trường đã cài `requirements.txt`, mở terminal tại **gốc repo**. Khi đã có log trong `logs/tensorboard/`, chạy:

```powershell
python -m tensorboard.main --logdir logs/tensorboard --host 127.0.0.1 --port 6006
```

Mở **[http://127.0.0.1:6006/](http://127.0.0.1:6006/)** trên trình duyệt và giữ terminal chạy. Chọn **Scalars**, lọc **Runs** theo M1/M2/M3/A1/L1/L2/L3 hoặc seed để so sánh. Các nhóm `loss`, `dice`, `iou` có đường train/validation; `learning_rate` thể hiện lịch LR. Trục **Step** là epoch; đặt **Smoothing = 0** để xem giá trị nguyên gốc. Nhấn **Ctrl+C** trong terminal để dừng.

- **Máy mới chưa có log:** tải [tensorboard.zip](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/tensorboard.zip), giải nén vào gốc repo để có `logs/tensorboard/`, rồi chạy lệnh trên. Chỉ xem log đã xuất không cần GPU, dữ liệu ảnh hoặc checkpoint.
- **Cổng 6006 đang được dùng:** mở trang TensorBoard đang chạy hoặc đổi thành `--port 6007` và truy cập `http://127.0.0.1:6007/`.

`history.csv` là bảng số liệu, không mở trực tiếp thành biểu đồ TensorBoard. Khi đã khôi phục đầy đủ các run theo kế hoạch cuối, xuất lại log bằng:

```powershell
python -m scripts.export_tensorboard --project-root . --final-plan
```

Lệnh xuất đủ 13 lượt, không train lại; nguồn không đổi được dùng lại để tránh trùng đường biểu đồ. Event được tái tạo từ `history.csv`, timestamp là lúc xuất log.

### 🔗 Chia sẻ log huấn luyện với giảng viên

Gửi giảng viên cả hai đường dẫn:

| Nội dung | Đường dẫn |
| --- | --- |
| Log TensorBoard của 13 lượt train | [Tải tensorboard.zip](https://github.com/trungnd06/2627-DL-Medical-Image-Segmentation/releases/download/step09-artifacts-20261201/tensorboard.zip) |
| Cách mở và đọc biểu đồ | [Hướng dẫn TensorBoard trong README](https://github.com/trungnd06/Medical-Image-Segmentation/blob/main/README.md#tensorboard) |

Người chỉ xem log có thể dùng môi trường Python riêng, không cần cài toàn bộ thư viện train. Giải nén `tensorboard.zip`, mở terminal tại thư mục chứa `logs/`, rồi chạy:

```powershell
python -m pip install "tensorboard>=2.18,<3"
python -m tensorboard.main --logdir logs/tensorboard --host 127.0.0.1 --port 6006
```

Mở `http://127.0.0.1:6006/`, chọn **Scalars** để xem loss, Dice, IoU và learning rate theo epoch. Việc xem log không cần dữ liệu ảnh, checkpoint hoặc GPU.

Khi chia sẻ, ghi rõ log được **tái tạo từ lịch sử `history.csv` đã lưu khi huấn luyện**; timestamp của event là thời điểm xuất, không thể hiện việc theo dõi trực tuyến trong lúc train. Địa chỉ `127.0.0.1:6006` chỉ dùng trên máy người xem, không phải link chia sẻ qua Internet. Sau khi gửi các đường dẫn trên, xác nhận giảng viên tải và mở được log.

<details>
<summary><strong>Khôi phục toàn bộ kết quả thực nghiệm</strong></summary>

Tải đủ chín Assets vào `logs/releases/42d4e631582c/`, rồi chạy từ gốc repo:

```powershell
$releaseDir = "logs/releases/42d4e631582c"
python -m scripts.package_artifacts --verify $releaseDir
Get-ChildItem "$releaseDir/*.zip" | Where-Object { $_.Name -ne 'source-snapshot.zip' } | ForEach-Object {
    Expand-Archive -LiteralPath $_.FullName -DestinationPath . -Force
}
python -m scripts.prepare_data --project-root . --download
python -m scripts.evaluate report
```

Lệnh kiểm tra SHA-256 cả ZIP và từng tệp. Giữ snapshot để kiểm tra đủ bộ; chỉ giải nén nó vào thư mục riêng khi cần source bước 9, không ghi đè code/báo cáo mới. Hai mục **Source code** GitHub tự tạo phản ánh commit gắn tag, khác snapshot các file làm việc trong gói.

SAM gốc tải/xác minh riêng bằng `python -m scripts.evaluate_sam --download-only`. Tạo bộ gói mới bằng `python -m scripts.package_artifacts`; lệnh không upload hoặc ghi đè gói cũ. Dùng `--output-dir logs/releases-new` khi đóng gói lần khác.

Run train: `results/<model>/<run_id>/`; suy luận cuối: `results/final/<lock_id>/<model>/seed<seed>/`; SAM: `results/SAM/`. Bảng/hình cuối: `results/tables/final_<id_ngắn>/`, `results/figures/final_<id_ngắn>/`. `coverage.json`, `findings.md`, CSV rà lỗi và metadata dùng để kiểm tra/tái tổng hợp.

</details>

<a id="structure"></a>

## 🗂️ Cấu trúc dự án

```text
Medical-Image-Segmentation/
├── notebooks/       # Gọi module, bảng và hình theo bước 01–09
├── src/             # Dataset, mô hình, loss, train và đánh giá
├── scripts/         # Lệnh terminal, demo và công cụ báo cáo
├── configs/         # Cấu hình thực nghiệm và protocol đã khóa
├── splits/          # ID cố định và quyết định rà ảnh dùng chung
├── slide+report/    # Báo cáo và slide PDF hoàn chỉnh
├── docs/assets/     # Banner, GIF và biểu đồ README
├── tests/           # Kiểm thử code
├── data/            # Ảnh/mask gốc tải cục bộ, không đưa lên Git
├── results/         # Run, weights và kết quả tự sinh, không đưa lên Git
├── logs/            # Cache, TensorBoard và gói cục bộ, không đưa lên Git
└── checkpoints/     # Weights SAM tải riêng, không đưa lên Git
```

<details>
<summary><strong>Xem đầy đủ chức năng từng file</strong></summary>

```text
Medical-Image-Segmentation/
├── .gitattributes                    # Quy tắc xuống dòng để giữ checksum khi checkout
├── README.md                         # Cài đặt và cách chạy
├── requirements.txt                  # Môi trường chung: dữ liệu, notebook, train và SAM
├── streamlit_app.py                  # Giao diện xem kết quả, so sánh và dự đoán ảnh
├── notebooks/                        # Gọi module, bảng và hình minh họa
│   ├── 01_download_data.ipynb        # Tải/xác minh nguồn và xem ảnh–mask
│   ├── 02_prepare_data.ipynb         # Thống kê, rà gần trùng và kiểm tra split
│   ├── 03_data_pipeline.ipynb        # Dataset, augmentation, batch và metric
│   ├── 04_train_unet.ipynb           # Train M1, learning curves và dự đoán
│   ├── 05_train_pretrained_unet.ipynb # Train M2/A1 và so sánh validation
│   ├── 06_train_segformer.ipynb      # Train M3, so sánh CNN/SegFormer và phân tích ảnh
│   ├── 07_loss_ablation.ipynb        # Train L1/L2/L3, so sánh loss với M2
│   ├── 08_sam_zero_shot.ipynb        # SAM đóng băng, điểm/box oracle và phân tích
│   └── 09_final_evaluation.ipynb     # Khóa cấu hình, lặp seed, test/ClinicDB và phân tích
├── configs/                          # Một cấu hình cho mỗi thí nghiệm
│   ├── unet.yaml                    # M1: U-Net khởi tạo ngẫu nhiên
│   ├── pretrained_unet.yaml         # M2: encoder ResNet34 ImageNet
│   ├── pretrained_unet_random.yaml  # A1: cùng kiến trúc, encoder ngẫu nhiên
│   ├── loss_dice.yaml               # L1: U-Net–ResNet34 ImageNet + Dice
│   ├── loss_focal.yaml              # L2: cùng mô hình + Binary Focal
│   ├── loss_tversky.yaml            # L3: cùng mô hình + Tversky
│   ├── segformer.yaml               # M3: encoder MiT-B0 ImageNet, decoder nhị phân
│   ├── sam.yaml                     # SAM ViT-B, nguồn/checksum và protocol S1/S2
│   ├── final_evaluation.yaml        # Kế hoạch model/seed và thiết lập đánh giá cuối
│   └── evaluation_lock.json         # Tạo ở bước 9: cấu hình/nguồn/checkpoint đã khóa
├── src/                              # Logic dùng chung
│   ├── datasets/
│   │   ├── download.py              # Nguồn dữ liệu, checksum và tải
│   │   ├── statistics.py            # Ghép cặp, diện tích và thống kê
│   │   ├── duplicates.py            # SHA-256, dHash/pHash và quyết định rà
│   │   ├── splitting.py             # Quy tắc chia theo nhóm và chống ghi đè
│   │   ├── audit.py                 # ID, checksum, độ bao phủ và nhóm bảo vệ
│   │   ├── preparation.py           # Điều phối chuẩn bị/kiểm tra dữ liệu
│   │   ├── reporting.py             # Bảng báo cáo dữ liệu
│   │   ├── dataset.py               # Dataset và DataLoader
│   │   ├── transforms.py            # Letterbox và augmentation đồng bộ
│   │   ├── preview.py               # Hình kiểm tra preprocessing
│   │   └── common.py                # Hằng số và tiện ích dữ liệu
│   ├── models/
│   │   ├── __init__.py              # Khởi tạo mô hình và nhận diện mã thí nghiệm
│   │   ├── unet.py                  # U-Net tự cài M1
│   │   ├── pretrained_unet.py       # U-Net–ResNet34 M2/A1
│   │   ├── segformer.py             # SegFormer-B0, nạp encoder theo revision/checksum
│   │   └── sam.py                   # Nạp/đóng băng SAM, preprocessing chính thức
│   ├── training.py                  # Lượt train, scheduler và checkpoint
│   ├── engine.py                    # Train/validation theo epoch
│   ├── losses.py                    # BCE+Dice, Dice, Focal, Tversky; bỏ padding
│   ├── metrics.py                   # Dice/IoU và khôi phục kích thước gốc
│   ├── visualization.py             # Kiến trúc, learning curves và overlay
│   ├── comparison.py                # Chọn run theo checksum và bảng so sánh
│   ├── model_analysis.py            # So sánh từng ảnh/nhóm kích thước và nạp checkpoint
│   ├── loss_comparison.py           # Đối chứng loss, bốn metric và overlay cùng ảnh
│   ├── sam_prompts.py               # Điểm EDT, box sát nhãn và chọn ứng viên
│   ├── sam_evaluation.py            # Suy luận S1/S2, checksum, CSV và mask gốc
│   ├── sam_reporting.py             # Bảng SAM riêng, phân tích theo ảnh và overlay
│   ├── evaluation_protocol.py       # Khóa protocol, chọn run và train seed còn thiếu
│   ├── final_evaluation.py          # Suy luận test/external, lưu mask và dùng lại kết quả
│   ├── final_reporting.py           # Bảng nhiều seed, nhóm kích thước và hình phân tích
│   ├── inference.py                 # Ảnh mới → mask/overlay gốc, không cần nhãn
│   ├── notebook_support.py          # Hiển thị kết quả, hình và bảng dùng chung
│   ├── experiment_logging.py        # Xuất CSV đã lưu thành TensorBoard
│   └── utils.py                     # Cấu hình và seed
├── docs/assets/                     # Banner, GIF và biểu đồ README
├── scripts/
│   ├── prepare_data.py              # Chuẩn bị/kiểm tra dữ liệu từ terminal
│   ├── preview_data.py              # Kiểm tra pipeline đầu vào
│   ├── train.py                     # Train bảy cấu hình kiến trúc/khởi tạo/loss
│   ├── export_tensorboard.py        # Tạo log TensorBoard, không train lại
│   ├── package_artifacts.py         # Đóng gói và kiểm tra bộ kết quả chia sẻ
│   ├── build_readme_assets.py       # Tạo GIF/biểu đồ từ kết quả đã lưu
│   ├── build_hero_animation.py      # Tạo banner động từ SVG, không cần dữ liệu
│   ├── evaluate.py                  # Bước 9: lock, lặp seed, đánh giá và tái tạo báo cáo
│   ├── evaluate_sam.py              # Đánh giá SAM hoặc đọc run đã lưu từ terminal
│   └── predict.py                   # Demo ảnh mới bằng checkpoint đã train
├── splits/                           # Đầu vào nhỏ cần theo dõi bằng Git
│   ├── kvasir_train.txt             # 700 ID train
│   ├── kvasir_val.txt               # 150 ID validation
│   ├── kvasir_test.txt              # 150 ID test
│   ├── clinicdb_external.txt        # 612 ID external
│   ├── duplicate_review.csv         # Quyết định rà ảnh hiện hành
│   ├── data_audit.json              # Hồ sơ kiểm tra gắn với checksum
│   └── review_history/              # Bằng chứng và snapshot quyết định rà
├── tests/                            # Kiểm thử code, không phải tập test
├── data/                             # Dữ liệu tải cục bộ, không đưa lên Git
│   ├── Kvasir-SEG/{images,masks}/
│   ├── CVC-ClinicDB/{images,masks}/
│   └── dataset_manifest.json        # Nguồn và checksum ảnh/mask
├── results/                          # Run, checkpoint, CSV và hình tự sinh
├── logs/                             # Kiểm tra, cache và sản phẩm cục bộ
├── checkpoints/                      # Trọng số SAM tải sẵn; trọng số train nằm trong run
└── slide+report/                     # Sản phẩm trình bày nhóm 12, AIT3001 4
    ├── Nhom12_DeTai02.pdf            # Báo cáo ACL tiếng Việt
    └── Nhom12_DeTai02_Slides.pdf     # 26 slide chính, dự phòng và tham khảo
```

</details>

<details>
<summary><strong>🧭 Đọc code theo luồng xử lý</strong></summary>

Điểm bắt đầu của một lượt train là `scripts/train.py`; notebook 04–07 gọi cùng hàm `run_training`:

```text
run_training                              # Điều phối một lượt train
├── create_dataloaders                     # Tạo các batch train/validation
│   └── PolypDataset.__getitem__
│       └── SegmentationTransform.apply    # Ảnh/mask → tensor, valid_mask, geometry
├── build_model / build_loss               # Chọn kiến trúc và hàm loss từ config
└── run_epoch                             # Lặp batch train, sau đó validation
    ├── model.forward → criterion.components
    ├── backward / optimizer.step          # Chỉ khi train
    └── binary_metrics / metrics_at_original_size
```

Sau mỗi epoch, `run_training` dùng validation Dice để cập nhật scheduler, checkpoint tốt nhất và bộ đếm early stopping; lưu `history.csv` và trạng thái lượt chạy.

| Hàm / lớp | Nhiệm vụ chính | File |
| --- | --- | --- |
| `prepare_data` | Kiểm tra cặp ảnh–mask, rà gần trùng và xác minh split đã chốt | [preparation.py](src/datasets/preparation.py) |
| `fingerprint_image`, `screen_duplicates` | Tạo hash ảnh, tìm nhóm trùng và đề xuất cặp gần trùng để rà | [duplicates.py](src/datasets/duplicates.py) |
| `PolypDataset.__getitem__`, `collate_samples` | Đọc một mẫu, sau đó ghép tensor thành batch; mask gốc giữ dạng danh sách | [dataset.py](src/datasets/dataset.py) |
| `SegmentationTransform.apply` | Biến đổi đồng bộ ảnh/mask, letterbox, chuẩn hóa và ghi geometry | [transforms.py](src/datasets/transforms.py) |
| `UNet.forward` | Encoder → bottleneck → decoder/skip → logits một kênh | [unet.py](src/models/unet.py) |
| `build_model` | Khởi tạo U-Net, U-Net–ResNet34 hoặc SegFormer theo config; hỗ trợ nạp checkpoint không tải lại encoder | [models/__init__.py](src/models/__init__.py) |
| `build_loss`, `components` | Chọn loss và tính các thành phần trên pixel hợp lệ, loại padding | [losses.py](src/losses.py) |
| `run_epoch` | Forward từng batch; cập nhật gradient khi train; tổng hợp loss và metric | [engine.py](src/engine.py) |
| `run_training` | Điều phối train/validation, LR, early stopping và lưu checkpoint | [training.py](src/training.py) |
| `restore_original_logits`, `binary_metrics` | Bỏ padding, khôi phục kích thước gốc và tính Dice/IoU/P/R từng ảnh | [metrics.py](src/metrics.py) |
| `load_protocol`, `select_run` | Xác minh cấu hình/checksum và chọn đúng run của thí nghiệm đã khóa | [evaluation_protocol.py](src/evaluation_protocol.py) |
| `result_tables`, `final_report` | Tổng hợp metric từng ảnh thành bảng nhiều seed và các bảng đối chứng | [final_reporting.py](src/final_reporting.py) |
| `oracle_prompts` | Tạo điểm S1 và box S2 từ mask thật, là thông tin oracle cần công bố | [sam_prompts.py](src/sam_prompts.py) |
| `run_sam_evaluation`, `report_sam` | Chạy SAM đóng băng và đọc kết quả prompt/metric/mask để báo cáo riêng | [sam_evaluation.py](src/sam_evaluation.py), [sam_reporting.py](src/sam_reporting.py) |
| `predict_image` | Demo ảnh RGB → mask/overlay gốc và metadata, không cần nhãn | [inference.py](src/inference.py) |
| `show_run_results` | Gọi các hàm đọc bảng/vẽ hình để trình bày kết quả trong notebook | [notebook_support.py](src/notebook_support.py) |
| `export_tensorboard` | Chuyển lịch sử CSV thành event TensorBoard, không train lại | [experiment_logging.py](src/experiment_logging.py) |

Luồng demo được tách thành ba bước trong `inference.py`: `_load_prediction_model` nạp mạng, `_predict_mask` tiền xử lý/forward/khôi phục hình học, `_save_prediction` ghi file đầu ra. Các hàm bắt đầu bằng `_` là bước nội bộ; khi đọc code, bắt đầu từ hàm điều phối rồi theo từng lời gọi.

Các phép tính mô hình, loss, metric và quy tắc train nằm trong bộ code đã khóa bằng checksum. Refactor phần chuẩn bị dữ liệu, hiển thị và tổng hợp kết quả giữ nguyên các file đã khóa để tiếp tục đọc được checkpoint và kết quả công bố.

</details>

## 📝 Báo cáo và tái lập

**[📄 Báo cáo](slide+report/Nhom12_DeTai02.pdf)** — ACL final, tiếng Việt, A4/hai cột, **7 trang nội dung chính, 8 trang tổng cộng**. Gồm kiến trúc, thiết lập, ablation, ca tốt/xấu, Limitations, đóng góp và công cụ hỗ trợ.

**[📽️ Slide thuyết trình](slide+report/Nhom12_DeTai02_Slides.pdf)** — **26 slide chính**, thêm dự phòng và tài liệu tham khảo; tiếng Việt, khung hình 16:9. Thời lượng dự kiến khoảng **11 phút 30 giây**, gồm demo. Trung: slide 1–12; Đức: 13–19; Toàn: 20–26.

Repo công khai hai bản PDF; nguồn LaTeX và công cụ biên dịch tài liệu được giữ cục bộ. Mã nguồn thực nghiệm, notebook và các lệnh tái tạo bảng/hình kết quả vẫn được cung cấp đầy đủ.

<details>
<summary><strong>Tái tạo bảng kết quả và hình README</strong></summary>

Sau khi khôi phục Release và dữ liệu theo hướng dẫn trên, chạy từ gốc repo:

```powershell
python -m scripts.evaluate report
python -m scripts.build_readme_assets
```

Các lệnh đọc kết quả đã lưu, không train/suy luận lại và không cần nguồn LaTeX. Bảng kiến trúc/pretraining/loss, nhóm kích thước và tài nguyên được ghi vào `results/tables/final_<id_ngắn>/`; hình phân tích ở `results/figures/final_<id_ngắn>/`. Nguồn hình README nằm trong `docs/assets/examples-provenance.json` và `docs/assets/provenance.json`. Banner tĩnh và huy hiệu SVG chỉnh trực tiếp trong `docs/assets/`.

Banner mở đầu dùng `docs/assets/hero.gif`, có bản tĩnh `hero.svg` cho chế độ giảm chuyển động. Tạo lại bằng `python -m scripts.build_hero_animation`; cần Chrome/Chromium/Edge trong PATH hoặc truyền `--browser <đường_dẫn_trình_duyệt>`. Công cụ dùng Pillow và websocket-client từ môi trường notebook, chỉ dựng hình từ SVG cục bộ, không cần dữ liệu hoặc model.

</details>

<details>
<summary><strong>Kiểm thử, checksum và làm việc nhóm</strong></summary>

```powershell
python -m unittest discover -s tests -v
python -m unittest discover -s tests -p test_repository_portability.py -v
```

- Dùng đường dẫn tương đối và cùng split; import module không tự tải, train hoặc ghi kết quả.
- Mã suy luận đã khóa được giữ nguyên byte để đọc lại kết quả đã công bố. Nếu thông báo thiếu thư viện trong `sam.py` hoặc `segformer.py` nhắc tên requirements cũ, dùng `python -m pip install -r requirements.txt`; hai file cài đặt cũ đã được hợp nhất vào file này.
- `.gitattributes` giữ byte checkout theo checksum, không phụ thuộc `core.autocrlf`: mã nguồn/split TXT dùng LF; CSV, `src/training.py` và một số JSON giữ CRLF theo hồ sơ gốc. Không chuyển xuống dòng hàng loạt hoặc tạo lại lock để bỏ qua lỗi checksum.
- Kiểm thử portability tạo checkout riêng, thử `core.autocrlf=true/false`; không tải dữ liệu/weights hoặc chạy các lượt train chính. Kiểm thử SAM dùng dữ liệu/mạng nhỏ, không tải checkpoint lớn.
- `.venv/`, ảnh gốc, cache, logs và weights không vào Git. Nguồn LaTeX giữ cục bộ; hai PDF nằm trong `slide+report/`, ảnh minh họa README trong `docs/assets/`.
- Release công khai đã có weights/log. Nhóm cần gửi link và xác nhận giảng viên nhận tài liệu. Theo cập nhật của nhóm, không cần nộp proposal/milestone riêng.

</details>

<a id="team"></a>

## 👥 Nhóm thực hiện

**Nhóm 12 · AIT3001 4**<br>
Phụ trách: **PGS.TS Nguyễn Việt Hà** và **Phạm Thị Kim Huệ**.

| Thành viên | MSSV | Phụ trách |
| --- | --- | --- |
| Nguyễn Đức Trung | 24022473 | U-Net baseline và pipeline dùng chung |
| Lê Minh Đức | 24022291 | Mô hình Transformer / SegFormer |
| Phạm Sỹ Toàn | 24022467 | Thí nghiệm loss và trực quan hóa |

<details>
<summary><strong>Bài báo và mã nguồn tham khảo</strong></summary>

[U-Net](https://arxiv.org/abs/1505.04597) · [Kvasir-SEG](https://github.com/DebeshJha/Kvasir-SEG) · [SegFormer](https://github.com/NVlabs/SegFormer) · [SMP](https://github.com/qubvel-org/segmentation_models.pytorch) · [SAM](https://github.com/facebookresearch/segment-anything). Danh mục tài liệu đầy đủ nằm trong [báo cáo PDF](slide+report/Nhom12_DeTai02.pdf).

</details>

<div align="center">
  <br>
  <a href="#top">↑ Trở về đầu trang</a>
</div>
