import asyncio
from raganything import RAGAnything, RAGAnythingConfig
# from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.llm.ollama import _ollama_model_if_cache, ollama_embed
from lightrag.utils import EmbeddingFunc

import os
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env", override=False)

async def main():
    # Set up API configuration
#    api_key = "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"
#    base_url = "your-base-url"  # Optional

    # Create RAGAnything configuration
    config = RAGAnythingConfig(
        working_dir="./rag_storage",
        parser="mineru",  # Parser selection: mineru or docling
        parse_method="txt",  # Parse method: auto, ocr, or txt
        enable_image_processing=False,
        enable_table_processing=True,
        enable_equation_processing=True,
    )

    # Define LLM model function
    def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
        return _ollama_model_if_cache(
            os.environ.get("LLM_MODEL"),
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
#            api_key=api_key,
#            base_url=base_url,
            **kwargs,
        )

    # Define vision model function for image processing
    def vision_model_func(
        prompt, system_prompt=None, history_messages=[], image_data=None, messages=None, **kwargs
    ):
        # If messages format is provided (for multimodal VLM enhanced query), use it directly
        if messages:
            return _ollama_model_if_cache(
                os.environ.get("LLM_MODEL"),
                "",
                system_prompt=None,
                history_messages=[],
#                messages=messages,      # non passare per Ollama
#                api_key=api_key,
#                base_url=base_url,
                **kwargs,
            )
        # Traditional single image format
        elif image_data:
            return _ollama_model_if_cache(
                "gpt-image-1",
                "",
                system_prompt=None,
                history_messages=[],
                messages=[
                    {"role": "system", "content": system_prompt}
                    if system_prompt
                    else None,
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_data}"
                                },
                            },
                        ],
                    }
                    if image_data
                    else {"role": "user", "content": prompt},
                ],
#                api_key=api_key,
#                base_url=base_url,
                **kwargs,
            )
        # Pure text format
        else:
            return llm_model_func(prompt, system_prompt, history_messages, **kwargs)

    # Define embedding function
    embedding_func = EmbeddingFunc(
        embedding_dim=1024,
        max_token_size=8192,
        func=lambda texts: ollama_embed(
            texts,
            embed_model="bge-m3",
#            api_key=api_key,
#            base_url=base_url,
        ),
    )

    # Initialize RAGAnything
    rag = RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        vision_model_func=vision_model_func,
        embedding_func=embedding_func,
    )

    # Process a document
    await rag.process_document_complete(
        file_path="/home/g22/Test-Prova/pdf_reports/DTR08/DTR08-App3.a-Final Product Description.pdf",
        output_dir="./output",
        parse_method="auto"
    )

    # Query the processed content
    # Pure text query - for basic knowledge base search
    text_result = await rag.aquery(
        "Have the clinical conditions and symptoms to be diagnosed, treated, or monitored been defined?",
        mode="hybrid"
    )
    print("Text query result:", text_result)

    # Multimodal query with specific multimodal content
    multimodal_result = await rag.aquery_with_multimodal(
    "Explain this formula and its relevance to the document content",
    multimodal_content=[{
        "type": "equation",
        "latex": "P(d|q) = \\frac{P(q|d) \\cdot P(d)}{P(q)}",
        "equation_caption": "Document relevance probability"
    }],
    mode="hybrid"
)
    print("Multimodal query result:", multimodal_result)

if __name__ == "__main__":
    asyncio.run(main())