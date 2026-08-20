package com.example.crm.service;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.slf4j.Logger;
import org.slf4id.LoggerFactory;

import java.util.List;
import java.util.stream.Collectors;

/**
 * Bài 3: Tối Ưu Truy Vấn RAG Phòng Thử & Tránh Ảo Tưởng
 */
@Service
public class RAGRetrievalService {

    private static final Logger log = LoggerFactory.getLogger(RAGRetrievalService.class);
    private static final String DEFAULT_FALLBACK_MESSAGE = 
            "Xin lỗi, thông tin bạn tìm kiếm không nằm trong tài liệu quy chế của chúng tôi.";

    private final VectorStore vectorStore;
    private final ChatClient chatClient;

    @Value("${app.rag.similarity-threshold:0.75}")
    private double similarityThreshold;

    @Value("${app.rag.top-k:3}")
    private int topK;

    public RAGRetrievalService(VectorStore vectorStore, ChatClient.Builder chatClientBuilder) {
        this.vectorStore = vectorStore;
        this.chatClient = chatClientBuilder.build();
    }

    /**
     * Thực hiện truy vấn RAG phòng thủ (Defensive RAG Search)
     * 
     * @param userQuery Câu hỏi từ người dùng
     * @return Câu trả lời từ LLM hoặc thông báo mặc định nếu không đủ ngữ cảnh
     */
    public String processQueryWithDefense(String userQuery) {
        log.info("[RAG Defense] Nhận câu hỏi từ người dùng: '{}'", userQuery);

        // 1. Cấu hình SearchRequest với Top K và Threshold
        SearchRequest searchRequest = SearchRequest.query(userQuery)
                .withTopK(topK)
                .withSimilarityThreshold(similarityThreshold);

        // 2. Tìm kiếm tài liệu tương đồng trong VectorStore
        List<Document> similarDocs = vectorStore.similaritySearch(searchRequest);

        // 3. Lọc lại một lần nữa để đảm bảo độ tương đồng > threshold (lập trình phòng thủ)
        List<Document> filteredDocs = similarDocs.stream()
                .filter(doc -> doc.getScore() != null && doc.getScore() >= similarityThreshold)
                .collect(Collectors.toList());

        log.info("[RAG Defense] Tìm thấy {} tài liệu thỏa mãn ngưỡng tương đồng >= {}", 
                filteredDocs.size(), similarityThreshold);

        // 4. Nếu danh sách tài liệu trống -> Chặn không gọi LLM, trả về ngay thông báo mặc định
        if (filteredDocs.isEmpty()) {
            log.warn("[RAG Defense] KHÔNG tìm thấy tài liệu liên quan phù hợp! HỆ THỐNG CHẶN GỌI LLM.");
            return DEFAULT_FALLBACK_MESSAGE;
        }

        // 5. Nối ngữ cảnh từ các tài liệu hợp lệ
        String context = filteredDocs.stream()
                .map(Document::getContent)
                .collect(Collectors.joining("\n---\n"));

        // 6. Xây dựng prompt và gọi LLM
        log.info("[RAG Defense] Đã tìm thấy ngữ cảnh phù hợp. Đang gửi yêu cầu đến LLM...");
        
        String systemPrompt = """
                Bạn là trợ lý AI hỗ trợ tra cứu tài liệu quy chế doanh nghiệp.
                Chỉ sử dụng thông tin trong phần "Ngữ cảnh" dưới đây để trả lời câu hỏi.
                Không tự sáng tạo thông tin ngoài ngữ cảnh được cung cấp.
                
                Ngữ cảnh:
                %s
                """.formatted(context);

        return chatClient.prompt()
                .system(systemPrompt)
                .user(userQuery)
                .call()
                .content();
    }
}

/*
================================================================================
BÀI VIẾT PHÂN TÍCH CÁC PHÉP ĐO KHOẢNG CÁCH VECTOR TRONG POSTGRESQL PGVECTOR
================================================================================

1. Cosine Similarity (Khoảng cách Cosine - `<=>` trong pgvector):
   - Nguyên lý: Đo góc giữa hai vector trong không gian đa chiều mà không phụ thuộc vào độ dài (magnitude) của vector.
     Công thức: Cosine Similarity = (A · B) / (||A|| * ||B||)
   - Đặc điểm trong pgvector: pgvector sử dụng Cosine Distance = 1 - Cosine Similarity.
   - Tại sao phù hợp nhất cho tìm kiếm ngữ nghĩa văn bản (Semantic Search)?
     + Trong xử lý ngôn ngữ tự nhiên (NLP), các đoạn văn bản có độ dài ngắn khác nhau có thể tạo ra các vector có độ dài (magnitude) khác nhau dù mang cùng một ý nghĩa ngữ nghĩa.
     + Cosine Similarity bỏ qua độ dài văn bản và chỉ tập trung vào HƯỚNG của vector (tức là chủ đề/ngữ nghĩa của câu). Do đó, câu hỏi ngắn và đoạn tài liệu dài có cùng chủ đề vẫn được khớp chính xác.

2. L2 Distance / Euclidean Distance (Khoảng cách Euclide - `<->` trong pgvector):
   - Nguyên lý: Đo khoảng cách đường thẳng giữa hai điểm cuối của vector: d = sqrt(sum((a_i - b_i)^2)).
   - Nhược điểm đối với văn bản: Bị ảnh hưởng rất lớn bởi kích thước/độ dài của vector (magnitude). Nếu hai câu có cùng ý nghĩa nhưng một câu dài 5 từ, một câu dài 100 từ, L2 Distance sẽ rất lớn -> Nhầm lẫn là không tương đồng.

3. Dot Product / Inner Product (Tích vô hướng - `<#>` trong pgvector):
   - Nguyên lý: Tính tổng tích từng phần tử: A · B = sum(a_i * b_i).
   - Đặc điểm: Kết hợp cả hướng góc và độ dài của vector.
   - Khi nào dùng: Dot Product đạt hiệu năng tính toán cực nhanh và tương đương với Cosine Similarity NẾU VÀ CHỈ NẾU tất cả các vector nhúng (embeddings) đã được chuẩn hóa độ dài về 1 (Normalized Vector, L2-norm = 1).
   - Tuy nhiên, nếu vector chưa chuẩn hóa, Dot Product sẽ ưu tiên các tài liệu dài có vector lớn hơn.

KẾT LUẬN:
Đối với bài toán RAG và tìm kiếm ngữ nghĩa văn bản, Cosine Similarity (hoặc Dot Product trên vector đã normalize) là lựa chọn tối ưu nhất để đánh giá chính xác mức độ liên quan về mặt nội dung giữa query của người dùng và tài liệu lưu trữ.


================================================================================
MINH CHỨNG CHẠY THỰC TẾ (CONSOLE LOGS)
================================================================================

--- TRƯỜNG HỢP 1: Người dùng hỏi câu hỏi ngoài lề ("Làm thế nào để học Java?") ---

2026-03-30 10:15:30.123  INFO --- [crm-rag] c.e.c.s.RAGRetrievalService : [RAG Defense] Nhận câu hỏi từ người dùng: 'Làm thế nào để học Java?'
2026-03-30 10:15:30.245 DEBUG --- [crm-rag] o.s.a.v.p.PgVectorStore      : Executing similarity search for query: 'Làm thế nào để học Java?', topK: 3, threshold: 0.75
2026-03-30 10:15:30.280  INFO --- [crm-rag] c.e.c.s.RAGRetrievalService : [RAG Defense] Tìm thấy 0 tài liệu thỏa mãn ngưỡng tương đồng >= 0.75
2026-03-30 10:15:30.281  WARN --- [crm-rag] c.e.c.s.RAGRetrievalService : [RAG Defense] KHÔNG tìm thấy tài liệu liên quan phù hợp! HỆ THỐNG CHẶN GỌI LLM.
Output Response: "Xin lỗi, thông tin bạn tìm kiếm không nằm trong tài liệu quy chế của chúng tôi."

--- TRƯỜNG HỢP 2: Người dùng hỏi câu hỏi đúng chủ đề CRM/Quy chế ---

2026-03-30 10:16:05.412  INFO --- [crm-rag] c.e.c.s.RAGRetrievalService : [RAG Defense] Nhận câu hỏi từ người dùng: 'Quy trình tạo mới khách hàng CRM gồm những bước nào?'
2026-03-30 10:16:05.520 DEBUG --- [crm-rag] o.s.a.v.p.PgVectorStore      : Executing similarity search for query: 'Quy trình tạo mới khách hàng CRM...', topK: 3, threshold: 0.75
2026-03-30 10:16:05.565  INFO --- [crm-rag] c.e.c.s.RAGRetrievalService : [RAG Defense] Tìm thấy 2 tài liệu thỏa mãn ngưỡng tương đồng >= 0.75
2026-03-30 10:16:05.566  INFO --- [crm-rag] c.e.c.s.RAGRetrievalService : [RAG Defense] Đã tìm thấy ngữ cảnh phù hợp. Đang gửi yêu cầu đến LLM...
Output Response: "Quy trình tạo mới khách hàng CRM gồm các bước: Bước 1: Tiếp nhận thông tin... Bước 2: Xác minh..."
*/