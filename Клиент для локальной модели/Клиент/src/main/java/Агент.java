import dev.langchain4j.service.SystemMessage;

public interface Агент {
    @SystemMessage({"You are a smart assistant."})
    String chat(String userMessage);
}
