# Chapter 4: Model Context Protocol (MCP)

> **What is MCP?** An open standard (by Anthropic) that lets LLMs connect to external data sources and tools through a unified interface — like "USB-C for AI."

---

## 4.1 Architecture

```
┌─────────────┐     MCP      ┌─────────────┐     ┌──────────┐
│  LLM / Host │◄────────────►│  MCP Server  │────►│ Database │
│  (Client)   │  JSON-RPC    │  (Adapter)   │     │ API, FS  │
└─────────────┘              └─────────────┘     └──────────┘
```

**The 3 Primitives:**
| Primitive | Who Controls | Description |
|---|---|---|
| **Tools** | Model-controlled | Functions the LLM can call (e.g., `querySales`) |
| **Resources** | Application-controlled | Data the app feeds to the LLM (e.g., file contents) |
| **Prompts** | User-controlled | Reusable prompt templates |

---

## 4.2 Building an MCP Server (Java)

```java
// MCP Server: Define tools that Claude/LLM can call via Model Context Protocol
// MCP provides a standardized interface for LLMs to access external systems and data
import io.modelcontextprotocol.server.McpServer;  // MCP server framework
import io.modelcontextprotocol.server.McpServerFeatures.SyncToolSpecification;  // Tool definition class
import io.modelcontextprotocol.spec.McpSchema.*;  // Standard MCP types and schemas

import java.util.Map;
import com.fasterxml.jackson.databind.ObjectMapper;  // JSON serialization/deserialization

public class SalesMcpServer {
    // In-memory sales database (replace with real DB/API in production)
    // Maps region → year → amount (e.g., APAC/2024 = $5.2M)
    private static final Map<String, Map<String, String>> SALES_DATA = Map.of(
        "APAC", Map.of("2024", "$5.2M"),  // APAC sales in 2024
        "EMEA", Map.of("2024", "$3.8M")   // EMEA sales in 2024
    );

    public static void main(String[] args) {
        var objectMapper = new ObjectMapper();  // For JSON/object conversion (Jackson library)

        // Step 1: Define a tool that the LLM can call
        // The tool wraps a function accessible to Claude/LLM through MCP protocol
        var querySalesTool = new SyncToolSpecification(
            // Tool metadata and schema
            new Tool(
                "query_sales",  // Tool name (what LLM calls via MCP)
                "Query sales data by region and year.",  // Description shown to LLM (helps with tool selection)
                // JSON Schema: strictly defines input parameters (type validation)
                objectMapper.valueToTree(Map.of(
                    "type", "object",  // Input is a JSON object
                    "properties", Map.of(  // Defines allowed properties
                        "region", Map.of("type", "string", "description", "Sales region"),  // String parameter
                        "year", Map.of("type", "integer", "description", "Year")  // Integer parameter
                    ),
                    "required", List.of("region", "year")  // LLM must provide both
                ))
            ),
            // Step 2: Handler function (Lambda that executes when LLM calls this tool)
            (exchange, request) -> {
                // Parse LLM-provided arguments from JSON to Map
                var args = objectMapper.convertValue(request.params(), Map.class);
                String region = (String) args.get("region");  // Extract region parameter
                String year = String.valueOf(args.get("year"));  // Extract year parameter (convert to String)
                // Lookup result in database
                String result = SALES_DATA
                    .getOrDefault(region, Map.of())  // Get region data (empty map if not found)
                    .getOrDefault(year, "No data");  // Get year data (return "No data" if not found)
                // Return result to LLM as TextContent (MCP protocol wrapper)
                return new CallToolResult(List.of(new TextContent(result)), false);
            }
        );

        // Step 3: Build MCP server with stdio transport
        // Stdio transport: listens on stdin, writes to stdout (standard Unix pipe convention)
        var server = McpServer.sync(new StdioServerTransportProvider())  // Use stdin/stdout for communication
            .serverInfo("sales-data", "1.0.0")  // Server metadata (name, version)
            .tools(querySalesTool)  // Register the tool (LLM can now discover it)
            .build();  // Create and initialize server

        // Server runs and blocks until Claude client disconnects
        // While running, LLM can call: query_sales(region="APAC", year=2024) -> "$5.2M"
    }
}
```

**With Spring Boot MCP Server Starter (simplified):**

```java
// Spring Boot MCP Server: Simplified tool registration using annotations
// The @Tool annotation makes methods automatically discoverable by LLM via MCP
import org.springframework.ai.tool.annotation.Tool;  // Marks methods as LLM-callable
import org.springframework.stereotype.Service;  // Spring service component

@Service  // Spring registers this as a managed singleton bean (lifecycle managed)
public class SalesTools {
    // In-memory sales database (Region → Year → Amount)
    private static final Map<String, Map<String, String>> SALES_DATA = Map.of(
        "APAC", Map.of("2024", "$5.2M"),  // APAC region sales data
        "EMEA", Map.of("2024", "$3.8M")   // EMEA region sales data
    );

    // @Tool annotation makes this method callable by the LLM via MCP protocol
    // Spring automatically generates JSON schema from method signature (parameter types, names)
    @Tool(description = "Query sales data by region and year")
    public String querySales(
        String region,  // LLM provides this string parameter
        int year        // LLM provides this integer parameter
    ) {
        // Lookup logic: find region, then year, return sales amount or "No data"
        return SALES_DATA
            .getOrDefault(region, Map.of())  // Get region map (returns empty Map if not found)
            .getOrDefault(String.valueOf(year), "No data");  // Get year value (convert year to string for key lookup)
    }
}
```

**Client config (e.g., Claude Desktop):**
```json
{
  "mcpServers": {
    "sales-data": {
      "command": "java",
      "args": ["-jar", "sales-mcp-server.jar"]
    }
  }
}
```

---

## 4.3 Context Window Management

**The Fundamental Constraint:** Every LLM has a fixed context window (e.g., GPT-4o = 128K tokens).

```java
// Java Code: Follow the inline explanations to understand the implementation
import com.knuddels.jtokkit.Encodings;
import com.knuddels.jtokkit.api.*;

import java.util.*;

public class ContextManager {

    private static final EncodingRegistry REGISTRY = Encodings.newDefaultEncodingRegistry();
    private static final Encoding ENCODING = REGISTRY.getEncodingForModel(
        ModelType.GPT_4O);

    public static int countTokens(String text) {
        return ENCODING.encode(text).size();
    }

    /**
     * Sliding window: drop oldest messages when context is full.
     */
    public static List<Map<String, String>> manageContext(
            List<Map<String, String>> messages, int maxTokens) {

        var result = new ArrayList<>(messages);
        int total = result.stream()
            .mapToInt(m -> countTokens(m.get("content")))
            .sum();

        while (total > maxTokens && result.size() > 1) {
            var removed = result.removeFirst();
            total -= countTokens(removed.get("content"));
        }
        return result;
    }
}
```

**Strategies:**
| Strategy | When to Use |
|---|---|
| **Sliding Window** | Chat apps — drop oldest messages |
| **Summarization** | Long conversations — summarize history |
| **RAG** | Large knowledge bases — retrieve only relevant chunks |
| **Map-Reduce** | Process documents too large for one call |

---

**Next:** [Chapter 5 — RAG Architectures & Embedding Techniques →](05_rag_architectures.md)
