# Thiết kế: neo túi vào cơ thể và tách lớp tay–túi

Ngày: 2026-12-01 · Dự án: `bag-tryon/` (web demo thử túi xách qua webcam, MediaPipe Pose + three.js)

## 1. Vì sao làm lại

Người dùng xem video kết quả v16 (`test-renders/bag-tryon-v16-tote.mp4`) và thấy sai ở rất nhiều cảnh:
túi đè lên tay (nhất là khi khoanh tay, tay đặt lên bụng), túi không xoay theo người, và vị trí
túi không "dính" vào một chỗ cố định trên cơ thể. Ý của người dùng: **xác định rõ túi nằm ở đâu
trên cơ thể, gắn túi vào vị trí đó, cố định theo bên dây đeo, rồi tách lớp kỹ hơn.**

Ba nguyên nhân gốc trong code hiện tại:

1. `bagPose.js` tính lại vị trí túi mỗi khung hình từ khoảng cách 2D tới các khớp. Bên đeo luôn là
   `rig.L` = **bên trái khung hình**, không phải một vai cố định của người, nên khi người xoay hẳn
   thì túi đổi bên.
2. Góc xoay (`bodyYaw`) lấy từ `z` của hai vai trong toạ độ ảnh, rất nhiễu, và túi chỉ xoay quanh
   trục đứng. Bộ khớp 3D theo mét (`worldLandmarks`) của MediaPipe chưa được dùng.
3. `armOcclusion.js` quyết định tay trước/sau bằng quy tắc 2D: tay chỉ được vẽ lên túi khi cẳng tay
   "nằm trong vùng thân" và đứng yên đủ 3 khung. Mọi trường hợp khác thì túi đè lên tay. Mặt nạ dùng
   để cắt là mặt nạ **cả người** của MediaPipe (khoảng 256 px), nên không tách được tay khỏi thân.

## 2. Mục tiêu, không làm, và những gì coi là thất bại

**Mục tiêu**
- Túi được neo vào **một điểm cố định trên một bên cơ thể**, xoay theo thân, và không bao giờ đổi
  bên khi người xoay ngang hay quay lưng.
- Tay và túi được tách lớp đúng. **Mép cắt tay phải khớp sát, vì đây là chỗ người xem soi nhiều
  nhất.** Đây là ưu tiên số 1.
- Vẫn mượt trên điện thoại như hiện nay.

**Không làm (trong đợt này)**
- Huấn luyện mô hình AI riêng.
- Vật lý dây đeo, nhập chiều cao, ô "túi chứa được gì".
- Thay mẫu túi miễn phí (việc này để sau, khi người dùng có mẫu sản phẩm riêng).

**Thất bại, kể cả khi về kỹ thuật vẫn "chạy được"**
- Dán dải nền trắng, hoặc mảng thân/quần áo, lên mặt túi (lỗi cũ: mặt nạ thô).
- Tay nhấp nháy, lúc ở trước lúc ở sau túi, khi tư thế không đổi.
- Túi nhảy sang bên kia người.
- Điện thoại tụt xuống khoảng 15 khung/giây. Người dùng đã từ chối mức này.

## 3. Ràng buộc

- Web, chạy trên điện thoại. Máy thử của người dùng: **iPhone XS (Safari), hiện khoảng 30 fps**.
- Giữ nền tảng hiện có: `@mediapipe/tasks-vision` (PoseLandmarker, đã bật `outputSegmentationMasks`)
  và three.js. Thư viện mới chỉ được thêm nếu chạy được trên iPhone XS.
- Demo một tuần, bắt đầu 2026-12-01.
- Code trong `bag-tryon/` chưa commit. Không commit khi người dùng chưa yêu cầu.
- Các kiểm tra hiện có phải tiếp tục đạt (`npm test`, `vite build`). Kiểm tra cho quy tắc cũ mà
  thiết kế này thay thế thì sửa lại, không xoá cho qua.

## 4. Những điều người dùng đã quyết

1. **Bên đeo cố định theo cơ thể.** Túi luôn ở cùng một bên của người (ví dụ vai phải), kể cả khi
   người quay lưng hay xoay ngang.
2. **Người dùng tự chọn bên đeo, mặc định là phải.** Thêm nút chọn "trái/phải" vào bảng chọn túi.
   Người dùng nói thêm "túi cũng cho người dùng tự chọn bên". *Cách hiểu của Claude (người dùng đã
   được nói lại, chưa phản đối):* một lựa chọn bên dùng chung cho cả ba kiểu đeo:
   - đeo vai: dây trên vai đã chọn, túi ở hông bên đó;
   - đeo chéo: túi ở hông bên đã chọn, dây vắt qua vai bên kia;
   - xách tay: tay bên đã chọn.
3. **Tay buông cạnh túi thì nằm TRƯỚC túi** ("có ai đeo túi mà tay ở sau túi đâu").
4. **Mép cắt tay là ưu tiên số 1.**
5. **Không chấp nhận tụt fps.** Phương án khoảng 15 fps trên điện thoại đã bị từ chối.
6. **Khi mép đẹp và fps mâu thuẫn: ưu tiên mép.** Chấp nhận tụt nhẹ (khoảng 22–25 fps trên iPhone
   XS), nhưng không xuống mức khoảng 15 fps.
7. **Áo dài tay không đạt mép khớp: vẫn cho tay ở trước túi**, chấp nhận mép kém hơn ở ca đó.
   Không quay về quy tắc 2D cũ. Chất lượng ca này phải được báo cáo bằng số, nhưng không chặn
   việc giao bản demo.
8. **Video thử thêm:** người dùng sẽ xem kết quả trên video mẫu trước, rồi mới quay thêm clip
   (áo dài tay, nền trong nhà) và gửi ảnh `?debug=1` trên iPhone XS. Vì vậy vòng đầu chỉ dùng video
   mẫu.

## 5. Bằng chứng đã có

### 5.1 Đo thử trên video mẫu (2026-12-01)

Video: `~/Downloads/Model posing _ Natural simple modeling poses _ Fashion model test shoot _ How to & visual tutorial_1080p.mp4`
(42 giây, 1920×1080, 25 fps). Đo 124 khung, 3 khung/giây. Script đo thử (bỏ đi sau) nằm ở
`/tmp/claude-1000/-home-dang-Documents-GitHub-Webcam-Ai/81cb68de-0ec7-4454-a4ca-12a49ad8743c/scratchpad/spike/spike.mjs`,
ảnh ghép kết quả ở thư mục `out/` cùng chỗ. Thư mục scratchpad có thể bị xoá, nên các kết quả được
chép lại dưới đây:

- **Bên trái/phải giữ đúng.** Khớp 12 (vai phải của người) vẫn đúng là vai phải kể cả khi người quay
  lưng (giây 7.0). Hộp thử neo ở hông phải nằm đúng bên đó suốt video.
- **Góc quay thân liền mạch** qua cả một vòng xoay (giây 5–8: 147° → 104° → 72° → −4° → −73° →
  −126° → −171°). Góc này tính từ khung thân dựng bằng `worldLandmarks` (vai, hông).
  Lưu ý: trong script, chiều "trước" bị đảo dấu, đối diện camera ra khoảng ±180°.
- **Camera affine.** Khớp các điểm `worldLandmarks` với điểm ảnh bằng bình phương tối thiểu, có
  trọng số theo độ hiện. Sai số trung bình 6–12 px (ở nửa độ phân giải) với cảnh toàn thân, tăng lên
  20–30 px với cảnh cận do chân nằm ngoài khung. Cách sửa: chỉ dùng điểm thân trên và các điểm
  đang hiện.
- **Độ sâu của tay so với mặt phẳng thân chỉ tin được một phần.**
  - Khoanh tay, tay trên ngực/bụng: cổ tay đo được ở trước thân 18–42 cm. Đúng ở mọi khung.
  - Tay buông cạnh người: lẽ ra khoảng 0, nhưng đo ra lại ở trước 5–16 cm, có lúc tới 22 cm.
  - Hai nhóm chồng lên nhau ở khoảng 15–22 cm. Vì vậy độ sâu chỉ đủ để quyết các ca rõ ràng.
    Ca tay buông thì dùng quyết định số 3: tay ở trước.

### 5.2 Cách Wanna làm (bản demo túi của Perfect Corp)

`perfectcorp.com/business/showcase/bags` nhúng `pf-bags.ar.wanna.fashion` (Wanna SDK 4.2.1). Đọc
`core.js` của họ thấy:
- Mô hình TFLite riêng, chạy bằng WASM trong worker, trả về điểm khớp và **mặt nạ riêng cho bàn
  tay + cẳng tay từng bên** (`leftHandForearmSegmentation`, `rightHandForearmSegmentation`), cùng
  mặt nạ mặt và điện thoại.
- `SolvePnPStep` (OpenCV) dựng tư thế 3D từ điểm khớp.
- Một hình người 3D trong suốt (`TAG_PERSON_OCCLUDER`, có khớp, đẩy lùi `OCCLUDER_Z_SHIFT = 0.025`)
  ghi vào bộ đệm độ sâu để che túi.
- Mặt nạ tay được dán lên **tấm phẳng đặt ở độ sâu của tay** (`TAG_SEGMENTATION_PLANE_LEFT_HAND` / `_RIGHT_HAND`).
- Mặt nạ được làm mượt theo thời gian với hệ số tuỳ chuyển động (`SmoothSegmentationStep`,
  `segmentationSmoothMultiplier = 0.7`), và điểm khớp được giữ ổn định bằng optical flow (PyrLK).

Bài học: mép tay của họ khớp vì **tay được tách riêng khỏi thân**, không phải vì mặt nạ người nét
hơn. Thiết kế này đi theo cùng cấu trúc, bằng những công cụ có sẵn.

## 6. Thiết kế

### 6.1 Khung thân 3D và điểm neo

- Mỗi khung hình dựng một **khung thân** từ `worldLandmarks` (đơn vị mét, gốc ở giữa hông):
  - hướng lên = từ giữa hông lên giữa vai;
  - hướng ngang = từ bên phải sang bên trái của người;
  - hướng trước = tích có hướng của hai hướng trên, lấy dấu sao cho người đối diện camera thì
    hướng trước chỉ về phía camera.
- Một **camera** chiếu điểm 3D của khung thân lên ảnh. Gợi ý: affine như bản đo thử, với điểm thân
  trên và trọng số theo độ hiện. Builder có thể chọn PnP hoặc phối cảnh nếu tốt hơn.
- **Điểm neo cho từng kiểu đeo** được tính trong khung thân, phía bên đã chọn. Đây là các điểm cố
  định trên cơ thể, dời đi được bằng các hằng số trong `TUNE`:
  - **Đeo vai:** dây trên đỉnh vai đã chọn; túi ở cạnh hông bên đó, lưng túi tựa vào hông, mặt túi
    hướng theo hướng trước của thân, nghiêng ra ngoài khoảng 10° như hiện nay.
  - **Đeo chéo:** túi trước hông bên đã chọn; dây vắt qua vai bên kia.
  - **Xách tay:** giữ logic hiện tại (cầm ở bàn tay khi tay buông, vắt trên cẳng tay khi khuỷu
    gập), nhưng cho tay bên đã chọn.
- **Xoay:** túi xoay quanh trục đứng theo góc quay của thân. Thân túi vẫn treo thẳng theo trọng
  lực, giữ phần đung đưa (`Pendulum`) và bộ làm mượt (`PoseSmoother`) như hiện nay. Góc quay của
  thân được làm mượt riêng và phải đi liền mạch qua ±180° (không nhảy khi đổi dấu).
- **Bên đeo** do người dùng chọn, gắn với khớp của MediaPipe (12/14/16/24 là bên phải của người,
  11/13/15/23 là bên trái). Không bao giờ suy ra bên từ vị trí trong ảnh. Chế độ gương (selfie)
  chỉ lật phần hiển thị, không đổi bên của người.
- **Thân che túi:** khi người xoay khiến túi nằm sau thân (quay lưng, túi ở bên phía xa), thân
  phải che túi. Có thể dùng hình thân vô hình trong three.js (như occluder của Wanna), và lấy mép
  theo mặt nạ người, vì ở đường viền ngoài với nền thì mặt nạ người đủ tốt.

### 6.2 Tách lớp tay – túi

Quy tắc thứ tự, cho từng tay, gồm cánh tay trên, cẳng tay và bàn tay:
1. **Mặc định tay ở TRƯỚC túi** (quyết định số 3).
2. Tay chỉ ở **sau** túi khi độ sâu 3D cho thấy rõ, **theo khoảng cách tới camera**, rằng phần tay
   đó ở xa camera hơn túi tại chỗ chồng nhau, với một khoảng cách vượt ngưỡng (khoảng 30 cm, tức
   vượt xa độ lệch khoảng 10 cm đo được ở mục 5.1). Có trễ (hysteresis) để không nhấp nháy.
   *(Lựa chọn của Claude.)* Cách so này cho kết quả đúng ở hai ca mà phép so "sau mặt phẳng lưng"
   bị sai:
   - người quay lưng: tay ở gần camera thì ở trước;
   - người xoay ngang với túi ở phía gần camera: tay phía xa thì bị túi che.

   Builder chỉnh ngưỡng cụ thể theo bộ khung đã đánh dấu.
3. **Ngoại lệ giữ lại từ bản cũ** (đã học trên video mẫu, xem `docs/handbag-tryon.md`):
   - xách tay: chỉ các ngón đang cầm che quai, phần quai còn lại vẫn thấy;
   - túi vắt trên cẳng tay: cẳng tay đó không che túi, vì quai vòng qua trước tay;
   - dây đeo vai nằm trên đỉnh vai: không có gì che.

Những quy tắc cũ dưới đây **bị thay thế**: "chỉ tay trong vùng thân mới che túi", "phải đứng yên 3
khung", "tay buông cạnh túi không vẽ lên túi". Chúng tồn tại chỉ vì mặt nạ thô, nên sẽ bỏ khi mặt
nạ mới đạt chuẩn ở mục 7.

### 6.3 Mặt nạ tay (phần quan trọng nhất)

Cần một mặt nạ **chỉ của tay, cho từng bên**, mép khớp với ảnh camera ở độ phân giải hiển thị.

Hướng gợi ý; builder chọn cách thực hiện, miễn đạt mục 7:
- **Vùng của tay:** dải quanh xương tay suy từ khớp (vai → khuỷu → cổ tay → bàn tay), nới rộng
  để chắc chắn bao trọn tay. Vùng này dùng để gán từng điểm ảnh cho tay trái hay tay phải.
- **Cái gì là tay trong vùng đó:**
  - lớp "da cơ thể" của ImageSegmenter `selfie_multiclass_256x256` (MediaPipe), rất mạnh khi tay
    để trần;
  - mặt nạ người để loại nền;
  - với tay mặc áo, phân biệt tay với thân bằng màu: lấy mẫu dọc tâm cẳng tay, so với mẫu thân ngay
    sau đó. Hoặc builder đề xuất cách khác.
- **Nắn mép theo ảnh thật:** lọc có hướng dẫn (guided filter), hoặc cách tương đương, trên GPU, ở
  độ phân giải hiển thị, để mép mặt nạ bám theo mép tay thật thay vì mép 256 px phóng to.
- **Làm mượt theo thời gian:** làm mượt nhiều khi đứng yên, ít khi chuyển động nhanh, như
  `SmoothSegmentationStep` của Wanna.
- **Tiết kiệm:** chỉ chạy phần mặt nạ khi tay thật sự chồng lên vùng túi hoặc dây. Hiện đã có
  `needsMask`, mở rộng nó ra.

Lưu ý: tay mặc áo dài tay cùng màu với áo thân là ca khó nhất. Phải đo và báo cáo chất lượng ca
này riêng, không gộp vào số trung bình.

## 7. Tiêu chí nghiệm thu (đo được)

Đo trên video mẫu bằng công cụ chạy từng khung (`tools/offline-render.mjs`, cùng code với app),
gồm hướng ngang, hướng dọc kiểu điện thoại (mô hình lite) và chế độ gương. *(Lựa chọn của Claude:)*
tiêu chí 3 và 4 phải đạt với **đúng cấu hình điện thoại**: mô hình pose lite, khung dọc ở độ phân
giải camera điện thoại, và đúng nhịp chạy segmenter mà điện thoại sẽ dùng. Đạt với cấu hình nặng
trên laptop thì không tính.

1. **Bên đeo:** 100% số khung có theo dõi được, túi nằm đúng bên đã chọn của người, kể cả đoạn
   quay lưng (giây 6.3–8.0). Đo cho cả trái lẫn phải.
2. **Xoay theo thân:** góc túi bám góc thân (sau làm mượt) trong khoảng ±15°, và không có bước
   nhảy nào lớn hơn 30° giữa hai khung liền nhau khi người xoay liên tục.
3. **Thứ tự lớp:** trên một bộ khung được đánh dấu tay (ai ở trước), đúng ≥ 95%. Bộ khung phải có
   khoanh tay, tay trên bụng, tay buông cạnh túi, tay đưa lên tóc, quay lưng. Không có lần nào tay
   tự đổi trước/sau khi tư thế không đổi.
4. **Mép cắt tay**, so với mặt nạ tay tham chiếu ở ít nhất 12 khung có tay chồng lên túi:
   - khoảng cách mép trung bình ≤ 2 px, và 95% điểm mép ≤ 4 px (đo ở 1080p);
   - điểm ảnh nền hoặc thân bị dán nhầm lên túi ≤ 0,5% diện tích túi.

   Cách làm mặt nạ tham chiếu do builder chọn (ví dụ dùng một mô hình tách nặng chạy offline, rồi
   kiểm tra bằng mắt). Nhưng mặt nạ tham chiếu phải được tạo ra **trước** khi chỉnh thuật toán,
   và giữ cố định trong suốt quá trình.
5. **Tốc độ:** trên iPhone XS mục tiêu ≥ 27 fps trên trang `?debug=1`, ngay cả khi tay chồng lên
   túi. Nếu chỉ đạt được mép khớp bằng cách tụt fps, chấp nhận tối thiểu 22 fps (quyết định số 6).
   Claude không có iPhone, nên:
   - đo thời gian thêm vào mỗi khung trên laptop. Ngân sách do builder đề xuất kèm lý do;
   - người dùng là người xác nhận cuối cùng trên iPhone XS.
6. **Không hồi quy:** `npm test` và `vite build` đạt. Có kiểm tra tự động cho: bên đeo cố định khi
   quay lưng, quy tắc "tay buông ở trước túi", và góc quay đi liền mạch qua ±180°. Mỗi kiểm tra
   phải hỏng trên code cũ và đạt trên code mới.
7. **Video so sánh** cũ/mới trên cùng các cảnh của `bag-tryon-v16-tote.mp4`, để người dùng tự xem.

## 8. Để builder tự quyết

- Camera affine, PnP hay phối cảnh; cách dựng hình thân/tay vô hình (capsule, mesh).
- Ngưỡng độ sâu và độ trễ cho quy tắc "tay ở sau".
- Thuật toán cắt mặt nạ cụ thể (lọc có hướng dẫn hay cách khác), độ phân giải, và có chạy
  segmenter mỗi khung hay không, miễn đạt mục 7.
- Cách tạo mặt nạ tham chiếu và bộ khung đánh dấu.
- Giao diện cụ thể của nút chọn bên, đặt trong bảng chọn túi.
- Cập nhật `docs/handbag-tryon.md` theo quy tắc mới.

## 9. Rủi ro

- **Tay mặc áo dài tay** có thể không đạt chuẩn mép. Khi đó vẫn giữ tay ở trước túi (quyết định
  số 7) và báo người dùng kèm số đo. Video mẫu không có ca này: tìm thêm một clip có sẵn (stock)
  có áo dài tay để đo sơ bộ, chờ clip thật của người dùng.
- **Chưa biết iPhone XS còn dư bao nhiêu sức.** Vì vậy thiết kế mặc định là phương án rẻ:
  segmenter chỉ chạy khi tay chồng lên túi, có thể chạy thưa. Laptop chỉ dùng để đo chi phí tương
  đối cho tới khi có ảnh `?debug=1` từ người dùng.
- **Thêm segmenter** có thể làm iPhone XS tụt fps. Nên đo chi phí ngay từ bước đầu; nếu vượt
  ngân sách, tính phương án chạy segmenter thưa hơn kết hợp optical flow.
- **Độ sâu 3D của tay bị lệch ra trước khoảng 10 cm** (mục 5.1). Quy tắc mặc định "tay ở trước"
  giảm được rủi ro này, nhưng ca tay ở sau lưng vẫn phụ thuộc vào độ sâu.
