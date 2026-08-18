package com.example.ai.service;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.document.Document;
import org.springframework.ai.reader.TextReader;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.stereotype.Service;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.stream.Collectors;

@Service
public class AiEtlService {

    private final ChatClient chatClient;

    public AiEtlService(ChatClient.Builder chatClientBuilder) {
        this.chatClient = chatClientBuilder.build();
    }

    public record ExtractedEntity(String entityName, String entityType, String context)
    public record ExtractionResult(List<ExtractedEntity> entities, String summary)

    public ExtractionResult processUnstructuredText(String rawText) {
        // Step 1: Extract document raw text using TextReader
        var resource = new ByteArrayResource(rawText.getBytes(StandardCharsets.UTF_8));
        TextReader textReader = new TextReader(resource);
        List<Document> documents = textReader.read();

        // Step 2: Combine / Transform the documents content
        String combinedContent = documents.stream()
                .map(Document::getContent)
                .collect(Collectors.joining("\n"));

        // Step 3: Transform & Extract entities using LLM and Map to Structured entity
        return chatClient.prompt()
                .user(u -> u.text("""
                        You are an expert AI ETL agent. Analyze the following content. 
                        Extract all important entities (like names, places, tech) and produce a clear summary.
                        
                        Content:
                        {text}
                        """).param("text", combinedContent))
                .call()
                .entity(ExtractionResult.class);
    } 
}