
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.service.AiServices;
import dev.langchain4j.http.client.jdk.JdkHttpClient;

import java.net.http.HttpClient;
import java.time.Duration;
import java.util.Scanner;

public class Main
{
    public static void main(String[] args)
    {
        OpenAiChatModel model = OpenAiChatModel.builder()
            .httpClientBuilder(JdkHttpClient.builder()
                .httpClientBuilder(HttpClient.newBuilder()
                    .version(HttpClient.Version.HTTP_1_1)))
            .baseUrl("http://localhost:8000/v1")
            .apiKey("dummy")
            .modelName("Qwen/Qwen2.5-3B-Instruct")
            .timeout(Duration.ofMinutes(30))
            .temperature(0.0)
            .maxTokens(512)
            .build();

        ChatMemory chatMemory = MessageWindowChatMemory.withMaxMessages(6);

        Агент agent = AiServices.builder(Агент.class)
            .chatModel(model)
            .chatMemory(chatMemory)
            .tools(new ЗагрузкаСтраницы())
            .maxToolCallingRoundTrips(5)
            .build();

        Scanner scanner = new Scanner(System.in);
        System.out.print("User: ");

        while (scanner.hasNextLine())
        {
            String message = scanner.nextLine();

            if (message.equals("exit"))
            {
                break;
            }

            try
            {
                System.out.println("Agent: " + agent.chat(message));
            }
            catch (Exception e)
            {
                System.out.println("Error: " + e.getMessage());
            }

            System.out.print("User: ");
        }

        scanner.close();
    }
}
