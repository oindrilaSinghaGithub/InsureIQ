
import { useState } from "react";
import {
  ShieldCheck,
  MessageSquare,
  FileText,
  GitCompare,
  Plus,
  Send,
  Menu,
  Sparkles,
  User,
  Bot,
} from "lucide-react";

function App() {
  const [activeTab, setActiveTab] = useState("chat");
  const [query, setQuery] = useState("");
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);

  const suggestions = [
    "Does my policy cover ambulance expenses?",
    "Explain the waiting periods",
    "What are the major exclusions?",
    "Summarize my insurance policy",
  ];

  // Send a question to the FastAPI backend
  const handleSend = async () => {
    if (!query.trim() || loading) return;

    const userQuery = query.trim();

    setMessages((prev) => [
      ...prev,
      { role: "user", text: userQuery },
    ]);

    setQuery("");
    setLoading(true);

    try {
      const response = await fetch("http://127.0.0.1:8000/ask", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ query: userQuery }),
      });

      if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
      }

      const data = await response.json();

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer,
        },
      ]);
    } catch (error) {
      console.error("InsureIQ API error:", error);

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: "Sorry, I couldn't connect to the InsureIQ backend. Please check whether the FastAPI server is running.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  // Generate a summary of the uploaded insurance policy
  const handleSummary = async () => {
    if (loading) return;

    setActiveTab("summary");
    setMessages([]);
    setLoading(true);

    try {
      const response = await fetch(
        "http://127.0.0.1:8000/summarize",
        {
          method: "POST",
        }
      );

      if (!response.ok) {
        throw new Error(`API error: ${response.status}`);
      }

      const data = await response.json();

      setMessages([
        {
          role: "assistant",
          text: data.answer,
        },
      ]);
    } catch (error) {
      console.error("Summary API error:", error);

      setMessages([
        {
          role: "assistant",
          text: "Unable to generate the policy summary. Please check whether the backend is running.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#0b1120] text-white flex">
      {/* Sidebar */}
      <aside className="w-64 bg-[#101827] border-r border-gray-800 p-5 hidden md:flex flex-col">
        <div className="flex items-center gap-3 mb-10">
          <div className="bg-blue-600 p-2 rounded-xl">
            <ShieldCheck size={24} />
          </div>

          <div>
            <h1 className="text-xl font-bold">InsureIQ</h1>
            <p className="text-xs text-gray-400">
              Policy Intelligence
            </p>
          </div>
        </div>

        <button
          onClick={() => {
            setActiveTab("chat");
            setMessages([]);
            setQuery("");
          }}
          className="flex items-center gap-3 bg-blue-600 hover:bg-blue-500 rounded-xl p-3 mb-6"
        >
          <Plus size={18} />
          New conversation
        </button>

        <p className="text-xs text-gray-500 uppercase mb-3">
          Workspace
        </p>

        <button
          onClick={() => setActiveTab("chat")}
          className={`flex items-center gap-3 p-3 rounded-lg mb-2 ${
            activeTab === "chat"
              ? "bg-gray-800"
              : "hover:bg-gray-800"
          }`}
        >
          <MessageSquare size={18} />
          Ask your policy
        </button>

        <button
          onClick={handleSummary}
          disabled={loading}
          className={`flex items-center gap-3 p-3 rounded-lg mb-2 ${
            activeTab === "summary"
              ? "bg-gray-800"
              : "hover:bg-gray-800"
          } disabled:opacity-50`}
        >
          <FileText size={18} />
          Policy summary
        </button>

        <button
          onClick={() => setActiveTab("compare")}
          className={`flex items-center gap-3 p-3 rounded-lg ${
            activeTab === "compare"
              ? "bg-gray-800"
              : "hover:bg-gray-800"
          }`}
        >
          <GitCompare size={18} />
          Compare policies
        </button>

        <div className="mt-auto border-t border-gray-800 pt-5">
          <div className="flex items-center gap-3">
            <div className="bg-gray-700 p-2 rounded-full">
              <User size={18} />
            </div>

            <div>
              <p className="text-sm font-medium">User</p>
              <p className="text-xs text-gray-400">
                InsureIQ Workspace
              </p>
            </div>
          </div>
        </div>
      </aside>

      {/* Main area */}
      <main className="flex-1 flex flex-col min-h-screen">
        <header className="h-16 border-b border-gray-800 flex items-center justify-between px-6">
          <div className="flex items-center gap-3">
            <Menu className="md:hidden" />

            <h2 className="font-semibold">
              {activeTab === "chat"
                ? "Policy Assistant"
                : activeTab === "summary"
                ? "Policy Summary"
                : "Policy Comparison"}
            </h2>
          </div>

          <div className="flex items-center gap-2 text-sm text-green-400">
            <span className="w-2 h-2 rounded-full bg-green-400"></span>
            AI Engine Online
          </div>
        </header>

        <section className="flex-1 flex flex-col items-center px-5 py-10">
          <div className="w-full max-w-3xl flex-1">
            {messages.length === 0 ? (
              <div className="text-center mt-16">
                <div className="inline-flex bg-blue-500/10 p-4 rounded-2xl mb-6">
                  <Sparkles
                    size={32}
                    className="text-blue-400"
                  />
                </div>

                <h1 className="text-3xl font-bold mb-3">
                  Understand your insurance.
                  <span className="text-blue-400">
                    {" "}Smarter.
                  </span>
                </h1>

                <p className="text-gray-400 mb-10">
                  Ask questions, explore coverage, and understand
                  complex insurance policy documents.
                </p>

                <div className="grid sm:grid-cols-2 gap-3 text-left">
                  {suggestions.map((item) => (
                    <button
                      key={item}
                      onClick={() => setQuery(item)}
                      className="border border-gray-700 hover:border-blue-500 bg-[#111c30] rounded-xl p-4 text-sm text-gray-300 transition"
                    >
                      {item}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="space-y-6">
                {messages.map((message, index) => (
                  <div
                    key={index}
                    className="flex gap-3"
                  >
                    <div className="bg-gray-800 p-2 rounded-lg h-fit">
                      {message.role === "user" ? (
                        <User size={18} />
                      ) : (
                        <Bot size={18} />
                      )}
                    </div>

                    <div className="bg-[#111c30] rounded-xl p-4 flex-1 whitespace-pre-wrap">
                      {message.text}
                    </div>
                  </div>
                ))}

                {loading && (
                  <div className="flex gap-3">
                    <div className="bg-gray-800 p-2 rounded-lg h-fit">
                      <Bot size={18} />
                    </div>

                    <div className="text-sm text-blue-400 p-3 animate-pulse">
                      InsureIQ is analyzing your policy...
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Input */}
          <div className="w-full max-w-3xl mt-10">
            <div className="flex items-center gap-3 bg-[#111c30] border border-gray-700 focus-within:border-blue-500 rounded-2xl p-3">
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleSend();
                }}
                placeholder="Ask anything about your insurance policy..."
                className="flex-1 bg-transparent outline-none text-sm px-2"
                disabled={loading}
              />

              <button
                onClick={handleSend}
                disabled={loading || !query.trim()}
                className="bg-blue-600 hover:bg-blue-500 disabled:opacity-40 disabled:cursor-not-allowed p-3 rounded-xl"
              >
                <Send size={18} />
              </button>
            </div>

            <p className="text-center text-xs text-gray-500 mt-3">
              InsureIQ can make mistakes. Verify important coverage
              decisions against your policy.
            </p>
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
