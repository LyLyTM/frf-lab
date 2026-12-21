# frf-lab

Phòng thí nghiệm số học chính xác cho **vùng dự đoán của Random Forest
đầu ra hàm** (functional-valued RF): vùng dự đoán là quả cầu mở tâm
tại dự đoán của rừng `m_hat(x)`, bán kính là phân vị `1-alpha` của
phân phối thực nghiệm các lỗi out-of-bag
`R_i^oob = d(Y_i, Y_hat_(i))` — theo Diego Serrano và
Eduardo García-Portugués, *Prediction regions for functional-valued
random forests* ([arXiv:2612.28190](https://arxiv.org/abs/2612.28190),
nộp 17/12/2026).

Toàn bộ chỉ dùng thư viện chuẩn Python. Analogue hữu hạn tự dựng:
đường cong quantile trên lưới 3 điểm `u ∈ {1/4, 1/2, 3/4}`,
`curve = loc + scale·z`, `z = (-1, 0, 1)`, nên khoảng cách
Wasserstein/L2 bình phương là `d2 = dloc² + (2/3)·dscale²` chính xác.
Biến dự báo `X ∈ {0, 1}`; theo DGP Mục 4 của bài báo
`Y = C - log(1+X) + (S + X²)·Phi^{-1}`, đặt `loc = C - X/2`,
`scale = S + X` với `(C, S)` rời rạc hữu tỉ, `E[C] = 1/4`,
`E[S] = 1/2`, nên `m(x) = (1/4 - x/2, 1/2 + x)` và lỗi radial
`d(Y, m(X))` độc lập với `X` (giả định c.2.2) ở kịch bản gốc. Cây là
stump tách theo `X`, lá lấy trung bình Fréchet (= trung bình từng
điểm) của mẫu bootstrap trong lá; lá rỗng fallback về trung bình
toàn cục của mẫu bootstrap. Rừng `B → ∞` tính dạng đóng (xem dưới),
độ bao phủ Type I–IV là `Fraction` chính xác bằng liệt kê vector đếm
của mẫu huấn luyện; `B` hữu hạn chính xác tại `B=1` và Monte Carlo
có seed ở quy mô bài báo (`n=400, B=200`, `C/S` liên tục, rừng chia
bin theo `X`).

## Phạm vi đọc bài báo

Đã đọc abstract và toàn văn HTML Mục 1–4: Fréchet mean/regression
(1), trọng số rừng (2), lỗi OOB (3), định nghĩa vùng dự đoán (4) —
lưu ý bất đẳng thức **nghiêm ngặt** `d < R_hat` — bốn loại độ bao
phủ Type I–IV, giả định (c.1)–(c.2), và thí nghiệm số Mục 4 trong
không gian Wasserstein `W2` (`n=400, B=200`, `alpha = 0,01/0,05/0,10`,
Type I báo cáo `0,992/0,946/0,910`). Bài báo không có chứng minh bao
phủ (để cho công trình sau) và không nói rõ: quy ước phân vị thực
nghiệm nào, điều gì xảy ra khi một quan sát không có cây OOB nào,
hay lá bootstrap rỗng. Ba khoảng trống đó là đối tượng đo chính ở
đây. Không số nào dưới đây tái lập mô phỏng của bài báo; MC ở bảng
14–15 là analogue tự dựng cùng DGP nhưng rừng chia bin cố định.

## Cài đặt và chạy

```bash
python3 -m unittest discover -s tests        # 26 test, ~14 giây
python3 benchmarks/bench_frf.py              # 15 bảng, ~56 giây
```

Không cần cài đặt; `pyproject.toml` chỉ để đóng gói.

## Nội dung chính (`frf_lab/core.py`)

- `types`, `m_true`, `radial_dist`, `oracle_coverage` — quần thể hữu
  hạn 6 kịch bản (base/hetero/loc_only/scale_only/corr/symmetric +
  rich), luật lỗi radial chính xác, quả cầu oracle tâm thật.
- `tree_pred`, `mhat_inf`, `oob_inf`, `loo_pred` — cây stump, rừng vô
  hạn dạng đóng, dự đoán OOB vô hạn, leave-one-out. Đẳng thức then
  chốt: do đối xứng đếm bootstrap trong lá,
  `m_hat_inf(x) = (1-p0)·leaf_mean + p0·outside_mean` với
  `p0 = ((n-l)/n)^n` là xác suất lá rỗng trong bootstrap; tương tự
  cho OOB khi điều kiện `K_i = 0`. Test đối chiếu cả hai với liệt kê
  toàn bộ vector đếm bootstrap.
- `exact_coverage` — độ bao phủ Type I/III chính xác + phân phối
  Type II/IV (bao phủ có điều kiện theo mẫu huấn luyện / theo `x`),
  theo `n`, `alpha`, quy ước bán kính, loại lỗi hiệu chuẩn
  (oob/inbag/loo), có/không tách cây, kịch bản.
- `exact_coverage_b1`, `prob_oob`, `prob_no_oob_tree`,
  `leaf_empty_prob`, `tree_pred_var` — `B` hữu hạn: xác suất bán
  kính không xác định, phương sai một cây (rừng `B` cây chia `B`).
- `split_conformal_oracle`, `quantile_conventions`,
  `frechet_median_interval`, `ball_monotone_fraction` — đối chứng
  conformal tách mẫu tâm oracle, các quy ước phân vị, trung bình
  Fréchet L1 (median, có thể không duy nhất), phần quả cầu còn là
  đường cong quantile đơn điệu.
- `mc_paper_scale` — MC liên tục quy mô bài báo, có biến thể hetero.

## Phát hiện chính

- **Quả cầu mở `<` là quyết định thật, không phải ký hiệu**: với lỗi
  radial có nguyên tử, nguyên tử tại đúng bán kính bị loại toàn bộ.
  Oracle tâm thật tại `alpha=1/2`: bao phủ mở `4/9 = 0,444`, đóng
  `2/3 = 0,667`, danh nghĩa `0,50`; tại `alpha=1/10`: mở `8/9`,
  đóng `1`. Conformal tách mẫu tâm oracle `m=39, alpha=1/4`: đóng
  `0,864` (nguyên tử thô nên bao phủ thừa), mở sụp `0,643`. Ở mẫu
  hữu hạn analogue này hiệu ứng nhỏ hơn nhiều (n=8, alpha=1/4: mở và
  đóng cùng `0,6899`; n=4 chênh `0,001`) vì bán kính OOB hiếm khi
  trùng đúng lỗi test — nhưng bất kỳ cài đặt nào làm tròn lỗi OOB
  (lưới quantile rời rạc, float32) đều tái tạo nguyên tử.
- **Đẳng thức co rút của rừng vô hạn**: dự đoán rừng vô hạn là trung
  bình lá co về phía trung bình ngoài lá với trọng số đúng bằng xác
  suất lá rỗng trong bootstrap `p0 = ((n-l)/n)^n` (lá 1/4: `0,316`;
  lá 2/8: `0,100`; lá 200/400: ~0). Fallback lá rỗng — chi tiết bài
  báo không nói — do đó là một cơ chế co rút (shrinkage) có công
  thức, không phải chi tiết cài đặt vô hại ở `n` nhỏ.
- **Bao phủ chính xác không đơn điệu theo `n`**: chỉ số order
  statistic `k = ceil((1-alpha)n)` nhảy bậc; tại `alpha=1/4` bao phủ
  Type I là `0,664` (n=4), `0,751` (n=6, k=5/6), tụt `0,690` (n=8,
  k=6/8), `0,760` (n=10, k=8/10) — dao động quanh danh nghĩa `0,75`
  thuần túy do độ hạt của phân vị thực nghiệm, trước mọi hiệu ứng
  ước lượng. Thay chỉ số conformal `ceil((n+1)(1-alpha))` tại n=8
  đẩy bao phủ `0,690 -> 0,823`, vượt danh nghĩa: hiệu chỉnh conformal
  nguyên vẹn là quá tay khi tâm cũng ước lượng từ cùng dữ liệu.
- **Quy ước phân vị không thống nhất thứ tự**: trên một danh sách lỗi
  cố định n=8, alpha=1/4, bán kính lower/higher `1,50`, nội suy tuyến
  tính `1,5625`, midpoint `1,625`, conformal `1,75` — "phân vị
  1-alpha của phân phối thực nghiệm" trong Định nghĩa 3.1 chưa đủ để
  tái lập bán kính.
- **Lỗi hiệu chuẩn quyết định tất cả** (n=8, alpha=1/4): OOB bao phủ
  `0,690`, leave-one-out `0,701` (hơi tốt hơn, bán kính lớn hơn một
  chút), còn lỗi in-bag (dự đoán trên chính dữ liệu huấn luyện) sụp
  `0,391` — đúng lý do bài báo dùng OOB, định lượng chính xác.
- **Vi phạm c.2.2 bị pooled coverage che giấu**: lỗi radial dị biệt
  theo `X` (scale noise phía x=1 gấp đôi) giữ bao phủ gộp gần danh
  nghĩa nhưng tách Type III `0,762` (x=0) so `0,609` (x=1) tại n=8,
  alpha=1/4; MC quy mô bài báo: Type I `0,901` tại alpha=0,10 trong
  khi Type III là `0,940/0,920/0,842` tại x=0/0,5/1. Rừng không tách
  cây cũng vậy: bao phủ gộp n=8 còn cao hơn rừng tách (`0,709` so
  `0,690`, bán kính phình `E[R²] 0,95` so `0,66`) nhưng khe x rộng
  hơn (`0,689/0,728`). Đây là dạng hỏng mà Type I không nhìn thấy —
  và Type III của chính bài báo tại x=1 (`0,864` tại alpha=0,10) đã
  gợi ý.
- **Type II/IV phân tán rộng ở n nhỏ**: bao phủ có điều kiện theo mẫu
  huấn luyện (alpha=1/4) có sd `0,272` tại n=4, `0,201` tại n=8,
  q05 `0,222/0,333`, và vẫn chạm cả `0` lẫn `1` — "bao phủ đúng
  trung bình" không nói gì về một mẫu huấn luyện cụ thể.
- **B hữu hạn và bán kính không xác định**: một quan sát là OOB với
  xác suất `(1-1/n)^n` (`0,316` tại n=4, `0,367` tại n=400); xác suất
  không có cây OOB nào là `(1-(1-1/n)^n)^B`, không đáng kể tại
  B=200 nhưng `~1-2%` tại B=10. Tại B=1, n=4: bán kính không xác
  định với xác suất đúng `3/32`, `E[#lỗi OOB] = 81/64`, bao phủ chỉ
  `0,413` tại alpha=1/4.
- **Hình học quả cầu**: trung bình Fréchet của các đường cong
  quantile vẫn là đường cong quantile (đơn điệu được bảo toàn), nhưng
  quả cầu dự đoán chứa cả đường cong không đơn điệu: tâm scale `1/2`,
  bán kính `1` thì chỉ `75,2%` diện tích quả cầu còn đơn điệu; tâm
  scale `0` còn `50%`. Vùng dự đoán trong `W2` nên được giao với nón
  đơn điệu khi diễn giải, nếu không một phần tư vùng là đối tượng
  không tồn tại trong không gian quantile. Trung bình Fréchet theo
  metric L1 (median từng điểm) có thể không duy nhất: khoảng median
  `[1,2]` cho mẫu 4 điểm — tính duy nhất (c.2.1) là giả định thật.
- **MC quy mô bài báo khớp định tính**: analogue liên tục n=400,
  B=200 cho Type I `0,987/0,941/0,903` tại alpha `0,01/0,05/0,10`
  (bài báo: `0,992/0,946/0,910`), Type III gần phẳng theo x khi
  c.2.2 đúng — cơ chế OOB hoạt động ở quy mô đó; các hỏng hóc ở trên
  là hiện tượng n nhỏ / quy ước / vi phạm giả định, không phải ở
  điểm vận hành của bài báo.

## English summary

Exact finite analogue of OOB prediction regions for functional-valued
random forests (Serrano & García-Portugués, arXiv:2612.28190):
three-point quantile curves, binary predictor, discrete rational
location/scale noise matching the paper's Section 4 DGP means, stump
trees. The infinite forest has a closed form — leaf mean shrunk
toward the outside mean with weight exactly the empty-bootstrap-leaf
probability `((n-l)/n)^n` — verified against brute-force bootstrap
enumeration, which makes Type I–IV coverage exact Fractions. Findings:
the open ball `<` in eq. (4) is a real decision under atomic radial
errors (oracle coverage 4/9 open vs 2/3 closed at alpha=1/2);
exact coverage is non-monotone in n through order-statistic
granularity (0.751 at n=6 vs 0.690 at n=8, alpha=1/4) and the
conformal index overshoots (0.823); quantile conventions disagree in
ordering; in-bag calibration collapses (0.391) vs OOB (0.690) and
LOO (0.701); heteroscedastic radial error (c.2.2 violated) and
no-split forests keep pooled coverage nominal while splitting
conditional coverage; Type II conditional coverage still spans
[0,1] at n=8; at B=1 the radius is undefined with probability 3/32
(n=4); only ~75% of a typical prediction ball consists of monotone
quantile curves. Seeded Monte Carlo at the paper's scale
(n=400, B=200) reproduces its Type I coverages qualitatively
(0.987/0.941/0.903 vs reported 0.992/0.946/0.910).

## Giấy phép

MIT.
