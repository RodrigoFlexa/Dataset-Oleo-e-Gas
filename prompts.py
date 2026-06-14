"""
Templates de prompt para resposta a questões de múltipla escolha.
"""

from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field


class StructuredAnswer(BaseModel):
    reasoning: str = Field(
        description="A brief description of the reasoning process that led to the choice of the alternative"
    )
    alternative: str = Field(
        description="Only the letter of the chosen alternative (e.g. A, B, C, D, or E — use whichever letter appears in the question)"
    )


answer_json_parser = JsonOutputParser(pydantic_object=StructuredAnswer)
str_parser = StrOutputParser()


def _normalize_language(language: str) -> str:
    lang = (language or "en").strip().lower()
    if lang.startswith("pt"):
        return "pt"
    return "en"


# alias mantido para compatibilidade (aponta para o parser de resposta)
json_parser = answer_json_parser


def get_formatted_template(language: str = "en") -> PromptTemplate:
    lang = _normalize_language(language)
    if lang == "pt":
        return PromptTemplate(
            template="""Instrução: seu objetivo é responder à questão de múltipla escolha abaixo.

Aplique princípios científicos relevantes - definições e leis fundamentais do seu conhecimento.

Use princípios científicos para sustentar os fatos e guiar sua lógica.
### QUESTÃO ALVO:
{question}

{format_instructions}
""",
            input_variables=["question"],
            partial_variables={
                "format_instructions": json_parser.get_format_instructions()
            },
        )

    return PromptTemplate(
        template="""Instruction: Your goal is to answer the target multiple-choice question below.

Apply relevant scientific principles - fundamental definitions and laws from your knowledge.

Use scientific principles to ground your facts and guide your logic.
### TARGET QUESTION:
{question}

{format_instructions}
""",
        input_variables=["question"],
        partial_variables={
            "format_instructions": json_parser.get_format_instructions()
        },
    )


def get_simple_template(language: str = "en") -> PromptTemplate:
    lang = _normalize_language(language)
    if lang == "pt":
        return PromptTemplate(
            template="""Instrução: seu objetivo é responder à questão de múltipla escolha abaixo.

Aplique princípios relevantes - definições e leis fundamentais do seu conhecimento.

Estruture sua resposta estritamente como:
1. **Raciocínio:** Explique a lógica passo a passo para chegar à resposta correta.
2. **Resposta:** Informe apenas a letra da alternativa correta (use a letra presente na questão, por exemplo A, B, C, D ou E).

### QUESTÃO ALVO:
{question}
""",
            input_variables=["question"],
        )

    return PromptTemplate(
        template="""Instruction: Your goal is to answer the target multiple-choice question below.

Apply relevant principles - fundamental definitions and laws from your knowledge.

Structure your response strictly as:
1. **Reasoning:** Explain the step-by-step logic to reach the correct answer.
2. **Answer:** State only the correct option letter (use whichever letter appears in the question, e.g. A, B, C, D, or E).

### TARGET QUESTION:
{question}
""",
        input_variables=["question"],
    )


FORMATTED_TEMPLATE = get_formatted_template("en")

SIMPLE_TEMPLATE = get_simple_template("en")
