import dev.langchain4j.service.SystemMessage;
public interface Агент
{
    @SystemMessage({
        "You are a smart assistant.",
        "Use fetchURL when the user asks to read a web page.",
        "Do not invent the content of web pages.",
        "If the tool reports binary content, explain that it cannot be read as text."
    })
String chat(String userMessage);
}