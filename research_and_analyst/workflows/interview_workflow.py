
import json
from html import escape

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.messages import get_buffer_string

from research_and_analyst.schemas.models import InterviewState, SearchQuery
from research_and_analyst.prompt_lib.prompt_locator import (
    ANALYST_ASK_QUESTIONS,
    GENERATE_SEARCH_QUERY,
    GENERATE_ANSWERS,
    WRITE_SECTION,
)
from research_and_analyst.logger import GLOBAL_LOGGER
from research_and_analyst.exception.custom_exception import ResearchAnalystException


class InterviewGraphBuilder:
    """
    Builds the interview workflow:
        1. Generate an analyst question.
        2. Search the web using Tavily.
        3. Generate an expert answer using retrieved context.
        4. Save the interview transcript.
        5. Generate a report section.
    """

    def __init__(self, llm, tavily_search):
        self.llm = llm
        self.tavily_search = tavily_search
        self.memory = MemorySaver()
        self.logger = GLOBAL_LOGGER.bind(module="InterviewGraphBuilder")

    # ------------------------------------------------------------------
    # Helper: Normalize Tavily results
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_search_results(raw_results):
        """
        Convert different Tavily output formats into:
        [{"url": "...", "content": "..."}]
        """

        if raw_results is None:
            return []

        # Some tools return JSON serialized as a string.
        if isinstance(raw_results, str):
            try:
                raw_results = json.loads(raw_results)
            except (json.JSONDecodeError, TypeError):
                # Plain text is still useful search context.
                return [{"url": "#", "content": raw_results}]

        # Handle dictionaries containing a results list.
        if isinstance(raw_results, dict):
            if isinstance(raw_results.get("results"), list):
                raw_results = raw_results["results"]
            else:
                raw_results = [raw_results]

        # Handle unexpected response types safely.
        if not isinstance(raw_results, list):
            return [{
                "url": "#",
                "content": str(raw_results),
            }]

        normalized = []

        for item in raw_results:
            if isinstance(item, dict):
                content = (
                    item.get("content")
                    or item.get("raw_content")
                    or item.get("snippet")
                    or item.get("text")
                    or ""
                )

                url = item.get("url") or item.get("href") or "#"

                normalized.append({
                    "url": str(url),
                    "content": str(content),
                })

            elif isinstance(item, str):
                # Never call .get() on a string.
                normalized.append({
                    "url": "#",
                    "content": item,
                })

            else:
                normalized.append({
                    "url": "#",
                    "content": str(item),
                })

        return normalized

    # ------------------------------------------------------------------
    # Step 1: Generate analyst question
    # ------------------------------------------------------------------
    def _generate_question(self, state: InterviewState):
        analyst = state["analyst"]
        messages = state["messages"]

        try:
            self.logger.info(
                "Generating analyst question",
                analyst=analyst.name,
            )

            system_prompt = ANALYST_ASK_QUESTIONS.render(
                goals=analyst.persona
            )

            question = self.llm.invoke(
                [SystemMessage(content=system_prompt)] + messages
            )

            self.logger.info(
                "Question generated successfully",
                question_preview=str(question.content)[:200],
            )

            return {"messages": [question]}

        except Exception as e:
            self.logger.error(
                "Error generating analyst question",
                error=str(e),
            )
            raise ResearchAnalystException(
                "Failed to generate analyst question", e
            )

    # ------------------------------------------------------------------
    # Step 2: Perform web search
    # ------------------------------------------------------------------
    def _search_web(self, state: InterviewState):
        try:
            self.logger.info("Generating search query from conversation")

            structure_llm = self.llm.with_structured_output(SearchQuery)
            search_prompt = GENERATE_SEARCH_QUERY.render()

            search_query = structure_llm.invoke(
                [SystemMessage(content=search_prompt)]
                + state["messages"]
            )

            # Support either a Pydantic object or a dictionary.
            if isinstance(search_query, dict):
                query_text = search_query.get("search_query", "")
            else:
                query_text = getattr(
                    search_query, "search_query", ""
                )

            query_text = str(query_text).strip()

            if not query_text:
                self.logger.warning("Generated search query is empty")
                return {
                    "context": ["[No search query was generated.]"]
                }

            self.logger.info(
                "Performing Tavily web search",
                query=query_text,
            )

            # TavilySearchResults accepts a query string.
            # Other Runnable tool versions may accept {"query": ...}.
            try:
                raw_results = self.tavily_search.invoke(query_text)
            except (TypeError, ValueError, KeyError) as first_error:
                self.logger.warning(
                    "Tavily string input failed; retrying with query dict",
                    error=str(first_error),
                )
                raw_results = self.tavily_search.invoke({
                    "query": query_text
                })

            search_docs = self._normalize_search_results(raw_results)

            if not search_docs:
                self.logger.warning("No search results found")
                return {
                    "context": ["[No search results found.]"]
                }

            formatted_documents = []

            for doc in search_docs:
                url = escape(doc["url"], quote=True)
                content = escape(doc["content"])

                formatted_documents.append(
                    f'<Document href="{url}">\n'
                    f"{content}\n"
                    f"</Document>"
                )

            formatted = "\n\n---\n\n".join(formatted_documents)

            self.logger.info(
                "Web search completed",
                result_count=len(search_docs),
            )

            return {"context": [formatted]}

        except Exception as e:
            self.logger.error(
                "Error during web search",
                error=str(e),
            )
            raise ResearchAnalystException(
                "Failed during web search execution", e
            )

    # ------------------------------------------------------------------
    # Step 3: Generate expert answer
    # ------------------------------------------------------------------
    def _generate_answer(self, state: InterviewState):
        analyst = state["analyst"]
        messages = state["messages"]
        context = state.get("context", ["[No context available.]"])

        try:
            self.logger.info(
                "Generating expert answer",
                analyst=analyst.name,
            )

            system_prompt = GENERATE_ANSWERS.render(
                goals=analyst.persona,
                context=context,
            )

            answer = self.llm.invoke(
                [SystemMessage(content=system_prompt)] + messages
            )

            answer.name = "expert"

            self.logger.info(
                "Expert answer generated successfully",
                preview=str(answer.content)[:200],
            )

            return {"messages": [answer]}

        except Exception as e:
            self.logger.error(
                "Error generating expert answer",
                error=str(e),
            )
            raise ResearchAnalystException(
                "Failed to generate expert answer", e
            )

    # ------------------------------------------------------------------
    # Step 4: Save interview transcript
    # ------------------------------------------------------------------
    def _save_interview(self, state: InterviewState):
        try:
            messages = state["messages"]
            interview = get_buffer_string(messages)

            self.logger.info(
                "Interview transcript saved",
                message_count=len(messages),
            )

            return {"interview": interview}

        except Exception as e:
            self.logger.error(
                "Error saving interview transcript",
                error=str(e),
            )
            raise ResearchAnalystException(
                "Failed to save interview transcript", e
            )

    # ------------------------------------------------------------------
    # Step 5: Write report section
    # ------------------------------------------------------------------
    def _write_section(self, state: InterviewState):
        context = state.get("context", ["[No context available.]"])
        analyst = state["analyst"]

        try:
            self.logger.info(
                "Generating report section",
                analyst=analyst.name,
            )

            system_prompt = WRITE_SECTION.render(
                focus=analyst.description
            )

            section = self.llm.invoke(
                [SystemMessage(content=system_prompt)]
                + [
                    HumanMessage(
                        content=(
                            "Use this source to write your section:\n"
                            f"{context}"
                        )
                    )
                ]
            )

            self.logger.info(
                "Report section generated successfully",
                length=len(section.content),
            )

            return {"sections": [section.content]}

        except Exception as e:
            self.logger.error(
                "Error writing report section",
                error=str(e),
            )
            raise ResearchAnalystException(
                "Failed to generate report section", e
            )

    # ------------------------------------------------------------------
    # Build and compile graph
    # ------------------------------------------------------------------
    def build(self):
        try:
            self.logger.info("Building Interview Graph workflow")

            builder = StateGraph(InterviewState)

            builder.add_node("ask_question", self._generate_question)
            builder.add_node("search_web", self._search_web)
            builder.add_node("generate_answer", self._generate_answer)
            builder.add_node("save_interview", self._save_interview)
            builder.add_node("write_section", self._write_section)

            builder.add_edge(START, "ask_question")
            builder.add_edge("ask_question", "search_web")
            builder.add_edge("search_web", "generate_answer")
            builder.add_edge("generate_answer", "save_interview")
            builder.add_edge("save_interview", "write_section")
            builder.add_edge("write_section", END)

            graph = builder.compile(checkpointer=self.memory)

            self.logger.info("Interview Graph compiled successfully")

            return graph

        except Exception as e:
            self.logger.error(
                "Error building interview graph",
                error=str(e),
            )
            raise ResearchAnalystException(
                "Failed to build interview graph workflow", e
            )

