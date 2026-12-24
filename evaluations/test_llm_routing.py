"""Offline orchestration contract checks. Model responses are mocked, not accuracy measurements."""
import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch
from backend.app.agents import router
from backend.app.agents.memory import BusinessMemory, MemoryUpdate, merge_memory
from backend.app.services.rag_selector import select_rag_strategy

def reply(route="direct", agents=None, **kw):
    return {"content": json.dumps({"route":route, "request":"Resolved request",
        "agents":agents or [], "response":"Hello!" if route == "direct" else "", **kw})}

class RoutingContract(unittest.TestCase):
    def run_route(self, state, response):
        mock = AsyncMock(return_value=response)
        with patch.object(router.OllamaService, "generate", mock):
            result = asyncio.run(router.route(state))
        self.assertEqual(mock.await_count, 1)
        return result, mock.await_args.kwargs, json.loads(mock.await_args.args[0][1]["content"])

    def test_unclassified_messages_use_llm(self):
        for q in ("can you help me start a bussiness",
                  "budget is 50000 and skills were i can cook", "a question with no old keywords"):
            with self.subTest(q=q):
                r, _, prompt = self.run_route({"question":q}, reply())
                self.assertEqual(r["route"], "direct")
                self.assertEqual(r["routing_method"], "llm")
                self.assertEqual(prompt["latest"], q)
                self.assertEqual(r["decision"]["agents"], [])

    def test_deterministic_routes_skip_router(self):
        for q in ("hello", "what is SWOT analysis"):
            with self.subTest(q=q):
                mock = AsyncMock(side_effect=AssertionError("Unexpected LLM call"))
                with patch.object(router.OllamaService, "generate", mock):
                    r = asyncio.run(router.route({"question": q}))
                self.assertEqual(mock.await_count, 0)
                self.assertEqual(r["route"], "direct")
                self.assertEqual(r["routing_method"], "deterministic_direct")

    def test_llm_selection_not_keyword_restricted(self):
        r, _, _ = self.run_route({"question":"Where can I get what we discussed?"},
            reply("agent", ["market"], search_queries=["Vizag seafood wholesalers"]))
        self.assertEqual(r["decision"]["agents"], ["market"])
        self.assertEqual(r["decision"]["search_queries"], ["Vizag seafood wholesalers"])

    def test_model_can_choose_direct_despite_research_words(self):
        r, _, _ = self.run_route({"question":"Explain market demand without research"}, reply())
        self.assertEqual(r["decision"]["agents"], [])

    def test_market_multiple_queries(self):
        r, _, _ = self.run_route({"question":"analyse", "context":"user: analyse shrimp weather, competition and demand in Vizag"},
            reply("agent", ["market"], search_queries=["Vizag shrimp weather", "Vizag shrimp competition", "Vizag shrimp demand"]))
        self.assertEqual(len(r["decision"]["search_queries"]), 3)

    def test_rag_selected_semantically(self):
        for mode in ("hybrid", "graph", "hybrid+graph", "agentic_hybrid", "agentic_hybrid_graph"):
            r, _, _ = self.run_route({"question":"Help with this issue"},
                reply("agent", ["strategy"], rag_mode=mode))
            # v1.7 deliberately normalizes automatic selection to Pinecone only.
            self.assertEqual(r["decision"]["rag_mode"], "agentic_vector" if mode.startswith("agentic") else "vector")
            s = select_rag_strategy("no specific keywords", requested_mode=mode)
            self.assertEqual(s.strategy, mode)

    def test_graph_unavailable_downgrade(self):
        s = select_rag_strategy("graph relationships", requested_mode="agentic_hybrid_graph", has_graph_index=False)
        self.assertEqual(s.strategy, "agentic_hybrid")
        self.assertFalse(s.use_graph)

    def test_budget_and_skill_memory(self):
        r, _, prompt = self.run_route({"question":"budget is 50000 and skills were i can cook",
                "business_memory":{"location":"Vizag", "goal":"Start a business"}},
                reply(memory_update={"budget":"50000","skills":"cooking"},
                      response="With 50000 and cooking skills, explore home food delivery in Vizag."))
        self.assertEqual(r["business_memory"], {"budget":"50000","location":"Vizag","skills":"cooking","goal":"Start a business"})
        self.assertEqual(prompt["confirmed_business_memory"]["location"], "Vizag")
        next_r, _, next_prompt = self.run_route({"question":"what should I do next", "business_memory":r["business_memory"]}, reply())
        self.assertEqual(next_prompt["confirmed_business_memory"]["budget"], "50000")
        self.assertEqual(next_r["business_memory"], r["business_memory"])

    def test_explicit_correction_and_clear(self):
        m = merge_memory(BusinessMemory(budget="50000",skills="cooking"),
            MemoryUpdate(budget="80000", clear=["skills"]))
        self.assertEqual(m.model_dump(exclude_none=True), {"budget":"80000"})

    def test_invalid_json_does_not_infer_agent(self):
        mock = AsyncMock(side_effect=[reply("agent"), reply("agent",["market"])])
        with patch.object(router.OllamaService, "generate", mock):
            r = asyncio.run(router.route({"question":"find sources"}))
        self.assertEqual(mock.await_count, 2)
        self.assertEqual(r["decision"]["agents"], ["market"])

    def test_attachment_lookup_routes_from_model(self):
        state = {"question":"Zephyr revenue", "private_documents":[
            {"filename":"forecast.txt", "chunks":[{"text":"private revenue 923456"}]}
        ]}
        r, kwargs, prompt = self.run_route(state, reply("agent", ["document"], intent="document"))
        self.assertEqual(r["decision"]["agents"], ["document"])
        self.assertTrue(prompt["attachment_present"])
        self.assertEqual(prompt["attachment_names"], ["forecast.txt"])
        self.assertNotIn("923456", json.dumps(prompt))
        self.assertIsNotNone(kwargs["schema"])

    def test_attachment_does_not_force_tool_for_unrelated_query(self):
        r, _, _ = self.run_route({"question":"Hello there",
            "private_documents":[{"filename":"forecast.txt"}]}, reply())
        self.assertEqual(r["route"], "direct")
        self.assertEqual(r["decision"]["agents"], [])

    def test_unavailable_document_retries(self):
        mock = AsyncMock(side_effect=[reply("agent",["document"]), reply()])
        with patch.object(router.OllamaService,"generate",mock):
            r = asyncio.run(router.route({"question":"summarize this report"}))
        self.assertEqual(mock.await_count, 2)
        self.assertEqual(r["route"], "direct")

    def test_compact_schema_and_no_answer_from_router(self):
        r, kwargs, _ = self.run_route({"question":"a question with no old keywords"}, reply())
        schema = kwargs["schema"]
        self.assertNotIn("$defs", schema)
        self.assertNotIn("response", schema["properties"])
        self.assertEqual(r["decision"]["response"], "")

    def test_repairs_memory_types_without_guessing(self):
        r, _, _ = self.run_route({"question":"Budget 50000 and skills cooking"},
            reply(memory_update={"budget":50000, "skills":["cooking", "baking"]}, rag_mode="none"))
        self.assertEqual(r["business_memory"], {"budget":"50000","skills":"cooking, baking"})

    def test_conflicting_direct_route_is_retried_not_dropped(self):
        mock = AsyncMock(side_effect=[reply("direct", ["market"]), reply("agent",["market"])])
        with patch.object(router.OllamaService, "generate", mock):
            r = asyncio.run(router.route({"question":"find current suppliers"}))
        self.assertEqual(r["decision"]["agents"], ["market"])
        self.assertEqual(mock.await_args_list[1].kwargs["schema"], "json")

    def test_ollama_inference_failure_retries_json_mode(self):
        from backend.app.services.llm import OllamaError
        mock = AsyncMock(side_effect=[OllamaError("local inference failed"), reply("agent", ["strategy"])])
        with patch.object(router.OllamaService, "generate", mock):
            r = asyncio.run(router.route({"question":"use knowledge base"}))
        self.assertEqual(r["decision"]["agents"], ["strategy"])
        self.assertEqual(r["routing_method"], "llm_retry")
        self.assertEqual(mock.await_args_list[1].kwargs["schema"], "json")

    def test_complex_planned_selection_is_preserved(self):
        r, _, _ = self.run_route({"question":"Compare five coconut businesses with market research, SWOT, cost scenarios and roadmap"},
            reply("planned",["market","finance","strategy","opportunity"], rag_mode="hybrid"))
        self.assertEqual(r["route"], "planned")
        self.assertEqual(len(r["decision"]["agents"]), 4)

    def test_failure_never_guesses_tools(self):
        mock = AsyncMock(side_effect=RuntimeError("unavailable"))

        with patch.object(router.OllamaService, "generate", mock):
            r = asyncio.run(router.route({
                "question": "Help me decide what to do next",
                "business_memory": {"budget": "50000"}
            }))

        self.assertEqual(r["route"], "fallback")
        self.assertNotIn("decision", r)
        self.assertEqual(r["business_memory"]["budget"], "50000")

    def test_failure_recovers_clear_market_intent(self):
        mock = AsyncMock(side_effect=RuntimeError("unavailable"))

        with patch.object(router.OllamaService, "generate", mock):
            r = asyncio.run(router.route({
                "question": "latest market price",
                "business_memory": {"budget": "50000"}
            }))

        self.assertEqual(r["route"], "agent")
        self.assertEqual(r["routing_method"], "capability_fallback")
        self.assertEqual(r["decision"]["agents"], ["market"])
        self.assertEqual(r["business_memory"]["budget"], "50000")

if __name__ == "__main__":
    unittest.main()
