import dev.langchain4j.agent.tool.Tool;
import dev.langchain4j.agent.tool.P;

import java.io.InputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.Locale;

public class ЗагрузкаСтраницы
{
    @Tool("Fetches the page by the requested URL and returns its content as a string.")
    public String fetchURL(@P("The address of the page to fetch") String url) 
    {
        try
        {
            System.out.println("fetchURL: " + url);

            HttpClient client = HttpClient.newBuilder()
                    .followRedirects(HttpClient.Redirect.NORMAL)
                    .connectTimeout(Duration.ofSeconds(15))
                    .build();

            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(url))
                    .header("User-Agent", "NLPLab6Bot/1.0 (https://github.com/VladLB20/NLP)")
                    .timeout(Duration.ofSeconds(30))
                    .GET()
                    .build();

            HttpResponse<InputStream> response = client.send(
                    request, HttpResponse.BodyHandlers.ofInputStream());

            try (InputStream body = response.body()) 
            {
                if (response.statusCode() < 200 || response.statusCode() >= 300)
                {
                    return "HTTP error: " + response.statusCode();
                }

                String contentType = response.headers()
                        .firstValue("Content-Type")
                        .orElse("")
                        .split(";")[0]
                        .trim()
                        .toLowerCase(Locale.ROOT);

                System.out.println("Content-Type: " + contentType);

                if (contentType.isEmpty())
                {
                    return "Unknown content type.";
                }

                if (contentType.startsWith("text/")
                        || contentType.equals("application/json")
                        || contentType.equals("application/xml")
                        || contentType.endsWith("+json")
                        || contentType.endsWith("+xml")) 
                {
                    byte[] data = body.readNBytes(6001);
                    if (data.length > 6000) 
                    {
                        return new String(data, 0, 6000, StandardCharsets.UTF_8) + "\n[Page content truncated]";
                    }
                    return new String(data, StandardCharsets.UTF_8);
                }

                return "This content is not supported as text. Think again.";
            }
        } 

        catch (Exception e) 
        {
            return "Error: " + e.getMessage();
        }
    }
}
