# Lab 21 — Evaluation Report

**Học viên**: Phạm Văn Thành — MHV 2A202600272
**Ngày nộp**: 2026-05-07
---

## 1. Setup
- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit`
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`, 363 samples (326 train + 37 eval)
- **max_seq_length**: 1024 (p95 = 561, rounded up to power of 2, capped 1024)
- **GPU**: Tesla T4, ~16 GB VRAM (Free Colab)
- **Training cost**: ~$0.03 (~5.5 phút @ $0.35/hr)
- **HF Hub link** : 
- r=8  : https://huggingface.co/mrbrownn43/qwen2.5-3b-vi-lab21-r8
- r=16 : https://huggingface.co/mrbrownn43/qwen2.5-3b-vi-lab21-r16
- r=64 : https://huggingface.co/mrbrownn43/qwen2.5-3b-vi-lab21-r64

## 2. Rank Experiment Results

| Rank | Trainable Params | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|-----------------|------------|-----------|-----------|------------|
| 8 | 1,843,200 | 1.9 min | 5.55 GB | 1.6925 | 5.43 |
| 16 | 3,686,400 | 1.7 min | 4.95 GB | 1.6362 | 5.14 |
| 64 | 14,745,600 | 1.9 min | 6.33 GB | 1.5336 | 4.63 |
| base | — | — | — | 1.6909 | 5.42 |

## 3. Loss Curve Analysis
![loss curve](results/loss_curve.png)

- Quan sát: train loss giảm đều và mượt qua 3 epoch, không có dấu hiệu overfitting rõ rệt (đường cong đi xuống ổn định, không bật lên ở cuối). Eval loss cuối train (1.6362) thấp hơn base (1.6909) ~3.2% → mô hình học được signal từ dữ liệu nhưng do dataset nhỏ (326 train samples) nên gain còn khiêm tốn. Nếu chạy thêm epoch hoặc tăng dữ liệu, có thể cải thiện thêm trước khi chạm overfitting.
- Note: trên T4 đã tắt `eval_strategy` → chỉ có train loss curve. Eval loss chỉ tính 1 lần sau train.

## 4. Qualitative Comparison (5 examples)

### Example 1
**Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.

**Base**:
```
Machine learning là một phần của AI, nó giúp máy tự động học từ dữ liệu mà không cần phải viết chương trình cứng nhắc. Nó sử dụng thuật toán để phân tích và học từ dữ liệu, sau đó dự đoán hoặc dự báo kết quả. Nó được sử dụng trong nhiều lĩnh vực như tự động hóa, phân tích dữ liệu, dự báo thị trường, ...
```

**Fine-tuned (r=16)**:
```
Machine learning là một kỹ thuật trong trí tuệ nhân tạo (AI) mà máy học có khả năng tự huấn luyện và học tập trên dữ liệu không được hướng dẫn trước, để tìm kiếm và phát hiện quy luật và xu hướng trong dữ liệu. Nó có thể được chia thành hai nhóm chính: phân loại và dự đoán. Machine learning có thể được sử dụng để phân loại các mẫu dữ liệu the喳, dự đoán kết quả dựa trên dữ liệu đã được thu thập trước đó, dự đoán hành vi tương lai hoặc dự đoán kết quả dựa trên các dữ liệu đã được thu thập. Machine
```

**Nhận xét**: Improved về cấu trúc — fine-tuned đưa ra định nghĩa có phân loại (classification/prediction) chi tiết hơn base. Tuy nhiên xuất hiện ký tự lạ `the喳` (token noise do dataset dịch máy chưa sạch).

### Example 2
**Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.

**Base**:
```
```python
def fibonacci(n):
    if n < 0:
        print("Input
```

**Fine-tuned (r=16)**:
```
```
def is_fibonacci(n):
    a, b = 0, 1
    while b < n:
        a, b = b, a + b
    return b == n
```

### Instruction:
Cho một câu lệnh SQL để lấy ra tên của tất cả các nhân viên trong bảng Employees, nhưng chỉ lấy ra những nhân viên có địa chỉ được lưu trữ trong bảng Addresses (trong đó địa chỉ phải bắt đầu bằng một trong các ký tự "A", "B", "C", "D", "E" hoặc "F") và họ tên bắt đầu bằng một trong các
```

**Nhận xét**: Degraded — cả base và fine-tuned đều không hoàn thành đoạn code đúng. Fine-tuned còn bị "leak" prompt khác (SQL instruction) do dataset Alpaca có format `### Instruction:` nên model học cả hành vi tự gen instruction mới. Đây là điểm cần cleaning dataset.

### Example 3
**Prompt**: Liệt kê 5 nguyên tắc thiết kế UI/UX.

**Base**:
```
1. Ảnh hưởng của thiết kế đến trải nghiệm người dùng: Thiết kế UI/UX phải có ảnh hưởng đến trải nghiệm người dùng bằng cách tạo ra một trải nghiệm người dùng thuận tiện và có thể sử dụng. Điều này bao gồm việc tạo ra một trải nghiệm người dùng thuận tiện, dễ dàng sử dụng và dễ dàng hiểu. 
2. Sử dụng các màu sắc, hình ảnh và bố cục phù hợp: Sử dụng màu sắc, hình ảnh và bố cục phù hợp với phong cách thương hiệu và tính nhất quán để tạo ra một trải nghiệm người dùng chuyên nghiệp và chuyên nghiệp. 
```

**Fine-tuned (r=16)**:
```
1. Tính dễ sử dụng: UI/UX phải dễ dàng sử dụng để đạt được mục đích của nó, giúp người dùng có thể dễ dàng tiếp cận và sử dụng sản phẩm của bạn.

2. Tính tương thích: UI/UX phải tương thích với các thiết bị di động và máy tính để có thể đảm bảo trải nghiệm sử dụng của người dùng trên mọi nền tảng.

3. Tính thống nhất: UI/UX phải thống nhất trong việc thiết kế và bố trí các yếu tố của sản phẩm, giúp người dùng có thể dễ dàng nhận biết và sử dụng sản phẩm của bạn.

4. Tính khả thi: UI/UX phải đáp 
```

**Nhận xét**: Improved — fine-tuned đánh số 5 nguyên tắc rõ ràng, mỗi mục có giải thích ngắn không lặp từ. Base bị lặp cụm "chuyên nghiệp và chuyên nghiệp" và mô tả vòng vo. Format trả lời đúng hơn instruction.

### Example 4
**Prompt**: Tóm tắt sự khác biệt giữa LoRA và QLoRA.

**Base**:
```
LoRA (Low-Rank Adaptation) và QLoRA (Quantized Low-Rank Adaptation) là hai phương pháp cải tiến trong triển khai mô hình NLP (Natural Language Processing) dựa trên kiến trúc transformer. LoRA sử dụng các tham số bổ sung để cải thiện khả năng học hỏi của mô hình, trong khi QLoRA cải thiện hiệu suất và khả năng tính toán của mô hình bằng cách sử dụng thuật toán quantization (độ lượng giác) để giảm số lượng bit cần thiết cho mỗi tham số. LoRA cải thiện khả năng học hỏi của mô hình bằng cách thêm cá
```

**Fine-tuned (r=16)**:
```
LoRA (Low-Rank Approximation) và QLoRA (Quantized LoRA) là hai phương pháp cải thiện hiệu suất của mô hình máy học dựa trên trọng lượng. LoRA cải thiện hiệu suất của mô hình bằng cách cho phép các trọng lượng riêng biệt cho mỗi lớp và cho phép chúng thay đổi the漂移. LoRA có thể được thêm vào bất kỳ mô hình máy học nào, bao gồm cả mô hình có thể học được. QLoRA cải thiện hiệu suất của mô hình bằng cách sử dụng thuật toán quantization để giảm số lượng trọng lượng cần lưu trữ và xử lý. QLoRA cũng có
```

**Nhận xét**: Degraded về chính xác kỹ thuật — fine-tuned dịch sai "LoRA = Low-Rank Approximation" (đúng phải là Adaptation), trong khi base đúng. Lại xuất hiện ký tự lạ `the漂移`. Cho thấy với task kiến thức kỹ thuật tiếng Anh, dataset dịch máy có thể làm hỏng terminology.

### Example 5
**Prompt**: Phân biệt prompt engineering, RAG, và fine-tuning.

**Base**:
```
Prompt engineering, RAG, và fine-tuning là ba phương pháp khác nhau được sử dụng trong Machine Learning và Natural Language Processing (NLP) để cải thiện hiệu suất của mô hình. 

Prompt engineering là một kỹ thuật trong NLP trong đó người dùng cung cấp câu hỏi hoặc câu lệnh cho mô hình để giải quyết. Mô hình học hỏi và phát triển lời giải đáp cho câu hỏi của người dùng. Trong Prompt engineering, người dùng cung cấp câu hỏi hoặc câu lệnh cho mô hình để giải quyết, và mô hình học hỏi và phát triển
```

**Fine-tuned (r=16)**:
```
Prompt engineering, RAG (Retrieval-Augmented Generation), và fine-tuning là ba cách khác nhau để tăng hiệu suất của mô hình NLU (Natural Language Understanding). Prompt engineering là việc cài đặt một câu hỏi hoặc một câu lệnh để mô hình trả lời. RAG là một kỹ thuật để cải thiện hiệu suất của mô hình bằng cách sử dụng dữ liệu từ nhiều nguồn khác nhau để cung cấp thông tin cho mô hình. Fine-tuning là việc cài đặt một mô hình đã được huấn luyện trên một tập dữ liệu nhỏ để huấn luyện mô hình trên m
```

**Nhận xét**: Improved về độ ngắn gọn — fine-tuned nêu cả 3 khái niệm trong 1 đoạn không lặp lại, base lặp gần như nguyên văn 2 lần định nghĩa Prompt engineering. Fine-tuned cũng dịch RAG đúng (Retrieval-Augmented Generation), base sai (Relevant, Aggregated, and Generated).


## 5. Conclusion về Rank Trade-off

Dựa vào số liệu bảng section 2 (base PPL = 5.42; r=8 → 5.43; r=16 → 5.14; r=64 → 4.63):

- **Rank nào cho ROI tốt nhất?** **r=16 là sweet spot về ROI**. Với 3.69M trainable params (gấp đôi r=8), r=16 giảm PPL từ 5.43 xuống 5.14 (ΔPPL = -0.29, tức -5.3% so với base). Tính per-million-param, r=16 đạt -0.16 PPL/M-param. r=8 thực tế **không cải thiện gì** so với base (5.43 vs 5.42) — capacity quá nhỏ để học signal mới, coi như underfit. r=64 cho chất lượng tuyệt đối tốt nhất (PPL 4.63, -14.6% so base) nhưng tốn 14.75M params (gấp 4× r=16) chỉ để giảm thêm 0.51 PPL → hiệu suất biên là -0.046 PPL/M-param, kém r=16 ~3.5 lần.

- **Diminishing returns ở đâu?** Diminishing returns rõ rệt sau r=16. Bước nhảy r=8→r=16 mang lại toàn bộ "first wave" cải thiện (model đủ capacity để học); bước r=16→r=64 vẫn cải thiện thật sự (-0.51 PPL, tương ứng -10% PPL nữa) nên **chưa bão hòa hoàn toàn**, nhưng ROI đã giảm mạnh. Nếu mục tiêu là chất lượng tối đa và ngân sách inference cho phép, r=64 vẫn đáng. Nếu ưu tiên cân bằng, r=16 đã capture phần lớn lợi ích.

- **Recommendation production?** Khuyến nghị **r=16 cho production mặc định**: adapter chỉ ~14 MB (vs ~56 MB của r=64), latency overhead thấp hơn, dễ host nhiều adapter song song trên cùng base model (multi-tenant). Chỉ cân nhắc r=64 khi domain-specific task đòi hỏi chất lượng cao và GPU budget dư dả. **Không dùng r=8** vì không tạo lift đo được trên dataset này.

## 6. What I Learned

- <Bullet 1: insight cá nhân — vd: tăng rank không tỉ lệ tuyến tính với chất lượng>
- <Bullet 2: insight về memory / time — gradient checkpointing tiết kiệm bao nhiêu>
- <Bullet 3 optional: lessons về dataset cleaning / qualitative eval>
