# rankone-lab

Mô phỏng đồ chơi của bài báo **"Exact Rank-One Inversion for
Nonequilibrium Steady States of Source-Driven Open Quantum Networks"**
(Shmuel Lorber, Yonatan Dubi, arXiv:2612.29332, nộp 17/12/2026):
https://arxiv.org/abs/2612.29332

## Bài toán

Một mạng lượng tử mở có Hamiltonian và môi trường cố định, chỉ trạng
thái được bơm vào thay đổi (ví dụ phức hợp quang hợp LH2 bơm ở các vị
trí khác nhau, hay mạng phân loại lượng tử QCN mà mỗi vector đầu vào
là một trạng thái bơm). Cách chuẩn tính lại trạng thái dừng không cân
bằng (NESS) cho từng nguồn, và nguồn yếu làm mỗi lần tính bị cứng
(stiff). Bài báo chứng minh: khi kích thích được bơm không kết hợp từ
chân không vào trạng thái nguồn `rho0` rồi cuối cùng quay về chân
không, Liouvillian chỉ phụ thuộc `rho0` qua một hạng hạng-một

```
L(rho0) = A + gamma |rho0>><<0|
```

với `A` không biết nguồn là gì. **Theorem 1:** `A` khả nghịch khi và
chỉ khi trạng thái dừng duy nhất và dân số chân không `p0 != 0`
(mạng không có trạng thái tối/bị bẫy), và khi đó
`rho_st = A^{-1} rho0 / Tr(A^{-1} rho0)`. Khử chân không còn khối
kích thích `A_ee` không chứa cả nguồn lẫn tốc độ bơm `gamma`:

```
rho_e = G rho0 / (Tr(G rho0) + 1/gamma),   G = (-A_ee)^{-1}   (6)
p0    = (1/gamma) / (Tr(G rho0) + 1/gamma)
```

nên một lần phân rã phục vụ mọi nguồn và mọi `gamma`, không cứng khi
`gamma` nhỏ hơn động lực nội tại 16 bậc độ lớn. Quan sát được là tỉ
số hai dạng nhỏ trên các nút đầu vào (Eq. 7), gradient chính xác tốn
thêm một lần giải liên hợp (Eq. 9). Bài báo báo cáo tăng tốc ~350x so
với SVD null-space từng đầu vào và 39x so với sparse direct từng đầu
vào khi huấn luyện QCN.

Repo này cài Liouvillian đầy đủ dựng từng jump operator (độc lập với
phân rã hạng-một), `A` và `A_ee`, hai solver hạng-một (đầy đủ và khử
chân không), các đối thủ chuẩn (trace-row replacement, SVD/eig
null-space dày, GMRES tự cài trên cả hai hệ, truyền RK4), tái hợp
nghiệm cơ sở trên nút đầu vào, dạng quan sát `X_O`/`Y`, gradient chính
xác, ánh xạ ngược nguồn↔trạng thái dừng, các cấu trúc trạng thái
tối/gần-tối, QCN 2-4-2 huấn luyện bằng Adam với gradient chính xác so
PSO, và mô hình đếm flop của Table 1/S3. Cần `numpy`.

## Chạy

```bash
python3 -m unittest discover -s tests -v            # 24 test
PYTHONPATH=. python3 benchmarks/bench_rankone.py    # 15 bảng, ~31 giây
```

## Phát hiện chính (đo được)

- **Tái lập thứ hạng độ chính xác của bài báo.** Quét độ cứng
  `gamma = s·||A_ee||`, `s = 1 .. 1e-16` (6 mạng N=6 theo ensemble
  S3): hạng-một và trace-row giữ lỗi khối kích thích ~1e-15 suốt dải;
  eig suy giảm đều 3e-15 → 5e-9; GMRES trên hệ trace-row hỏng từ
  `s ~ 1e-10` (lỗi 5e-8 → 6e-5 ở 1e-12 → ~1 ở 1e-16) trong khi GMRES
  trên `A_ee` đứng yên ở 1,5e-14; SVD null-space sụp đột ngột ở
  `s = 1e-16` (lỗi trung vị 0,83). Đúng kết luận bài báo: lợi thế độ
  chính xác là so với eig/null-space/iterative trên `L`, còn so với
  trace-row trực tiếp thì lợi thế là chi phí. Lưu ý lỗi tuyệt đối
  toàn trạng thái giấu lỗi này: ở `gamma=1e-15` lỗi tuyệt đối chỉ
  2e-14 trong khi lỗi tương đối khối kích thích đã 0,53 — lý do bài
  báo dùng metric khối kích thích.
- **Vòng LH2-like** (9 site, khử pha 10/ps, `gamma/||A_ee|| =
  1,4e-12` như LH2 dưới nắng): `p0 = 0,9999999994`, dân số site có
  điều kiện vẫn tính sạch bằng hạng-một, trong khi SVD đã lỗi tương
  đối 4,3e-6 ở khối kích thích. Thời gian lưu trú `Tr(G rho0)` không
  phụ thuộc `gamma`; thời gian chu kỳ `Tr(Y rho0) = dwell + 1/gamma
  = 1/(gamma p0)` kiểm chứng đúng từng chữ số.
- **Chi phí nhiều nguồn.** Ở `D=400` (N=19, `n_in=4`): 10.000 nguồn
  tốn 0,71 giây (cơ sở 16 nghiệm + tái hợp) so với trace-row
  ~186 ms/nguồn và SVD ~780 ms/nguồn đo trên máy này (kèm dựng ma
  trận; bài báo loại trừ assembly và dùng sparse LU nên số tuyệt đối
  khác, thứ hạng giống). Mô hình flop: dense null/rank-one 30x ở 1
  nguồn → 72.900x ở 10.000 nguồn, nhưng sparse (hằng số giả định S3)
  chỉ 1,2x → 17x và bão hoà — lợi thế lớn nhất ở đại số dày, đúng
  cảnh báo của bài báo. Một nguồn duy nhất thì hạng-một không thắng
  trace-row (tỉ lệ flop 1,0x).
- **QCN 2-4-2** (30 tham số, 40 vector huấn luyện, bài toán overlap
  S5): Adam với gradient chính xác đạt cost cuối của PSO
  (150 vòng × 25 hạt = 3.750 lần đánh giá) sau 95 bước, cost
  0,531 → 0,457, accuracy kiểm chứng 0,916 (seed/init khác bài báo:
  0,492/0,96–0,99). Một lần đánh giá cost qua SVD tốn 277 ms so với
  2,9 ms hạng-một (~96x). Quét cỡ lớp ẩn: speedup 42x/90x/199x/196x
  tại D=49/81/169/289, cùng bậc với bài báo (27/52/176/263) dù ở đây
  là dense LU thay sparse.
- **Biên Theorem 1 là thật và sắc.** Site bị bẫy (không lối ra,
  không coupling): `smin(A_ee) = 0`, `L` có nullity 2, không có NESS
  duy nhất. Coupling yếu `c` tới phần còn lại: dwell của nguồn tại
  site đó ~ `1/c²` (123.100 ở c=0,001; 1.262 ở 0,01; 44 ở 0,1) và
  `p0` sụp về 0 — gần-tối không phá công thức nhưng giết điều kiện
  số và dân số chân không. Trạng thái tối tập thể (hai site chung một
  lối ra): dwell trạng thái phản đối xứng 2.010 ở tách mức 0,01 so
  10 của trạng thái sáng; khử pha cũng làm sáng được (dwell 210 ở
  khử pha 0,01) — hai cơ chế phá tối khác nhau cho cùng một thang
  dwell.
- **Nguồn kết hợp vs hỗn hợp** cùng dân số: khoảng cách NESS
  `||rho_coh - rho_inc||_1 = 0,21` khi không khử pha, giảm còn
  0,0045 ở khử pha 10 — tính kết hợp của nguồn chỉ sống sót khi môi
  trường không xoá nó, và công thức hạng-một bắt được cả hai vì nó
  tuyến tính theo `rho0` đầy đủ.
- **Ánh xạ ngược và tập đạt được:** khôi phục nguồn từ trạng thái
  dừng đích sai số 3e-15, nhưng 0/200 trạng thái đích ngẫu nhiên đạt
  được từ 2 nút đầu vào (điều kiện PSD + support của S2 rất chặt).
  Vi phạm giả thiết M3 (drive kết hợp chân không–site `Omega`): công
  thức hạng-một sai 0,002/0,022/0,12 tại `Omega = 0,01/0,1/0,5` —
  sai số tuyến tính theo drive, không có ngưỡng an toàn miễn phí.
- **Gradient chính xác** khớp sai phân trung tâm tới 1e-11 ở
  `eps=1e-5`; FD tự nó là phía nhiễu (lỗi 8e-9 ở eps=1e-3, 5e-10 ở
  1e-7). Dạng quan sát: đường liên hợp thắng khi `N_O + 1 < n_in²`
  (16 với `n_in=4`), `Y` xác định dương (trị riêng 42,6–51,9),
  10.000 kỳ vọng từ dạng tốn 0,20 giây không cần giải thêm.

## Giới hạn

- Dense `numpy` thay sparse LU/SuperLU của bài báo; thời gian tuyệt
  đối và speedup ở N lớn không so trực tiếp được (bài báo: fill của
  sparse LU làm speedup bão hoà 260–350x). Ở đây `RankOneSolver` giữ
  nghịch đảo dày của `-A_ee` làm vật thay cho phân rã LU.
- GMRES tự cài restart 200/tol 1e-14 như S3 nhưng không tiền điều
  kiện và kiểm tra residual mỗi 5 vòng Arnoldi; điểm hỏng tuyệt đối
  phụ thuộc cài đặt, thứ hạng thì không.
- QCN một seed, init `N(0, 0,5²)` trên 30 tham số tự do; cost/accuracy
  không tái lập số của bài báo, chỉ tái lập cơ chế (gradient chính
  xác thay PSO, speedup theo D).
- Truyền RK4 chỉ dùng ở `gamma` vừa; số bước tới `t=200/gamma` tăng
  như `1/gamma` (2 triệu bước ở gamma=0,005, h=0,02) trong khi khe
  thư giãn chỉ giảm chậm — chi phí propagation do thang bơm quyết
  định, không do vật lý nội tại.

## English summary

Toy simulation of Lorber & Dubi, arXiv:2612.29332: exact rank-one
inversion for nonequilibrium steady states of source-driven open
quantum networks. Implements the full Liouvillian built jump by jump,
the rank-one decomposition `L = A + gamma |rho0>><<0|`, Theorem 1 and
the vacuum-eliminated formula (Eq. 6), trace-row/SVD/eig/GMRES/RK4
competitors, input-basis recombination, observable forms (Eq. 7),
exact gradients (Eq. 9), the inverse map, dark/near-dark
constructions, a 2-4-2 quantum classification network trained with
Adam vs PSO, and the Table 1 flop model. Findings: rank-one and
trace-row stay at machine precision down to stiffness 1e-16 while SVD
collapses (median excited-block error 0.83), eig degrades to 5e-9 and
GMRES on the full system fails from 1e-10; 10,000 sources at D=400
take 0.71 s vs ~186 ms/source trace-row; QCN cost evaluation is
42–199x faster than the SVD route for D=49–289 and exact-gradient
Adam reaches PSO's final cost in 95 steps vs 3,750 evaluations;
near-dark dwell times scale as 1/coupling^2 and the Theorem 1
boundary (dark states, nullity 2) is sharp. 24 tests, 15 benchmark
tables, numpy only.
