import json
from typing import List, Optional, Type, TypeVar
from ollama import AsyncClient
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class OllamaRouter:
    """Async wrapper around Ollama supporting multimodal inputs and JSON schemas."""

    def __init__(self, host: str = "http://localhost:11434"):
        self.client = AsyncClient(host=host)

    async def verify_connection(self) -> List[str]:
        """Returns list of locally available Ollama model names."""
        resp = await self.client.list()
        return [m.model for m in resp.models]

    async def generate_structured(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
        images: Optional[List[bytes]] = None,
        temperature: float = 0.2,
    ) -> T:
        messages = [{"role": "system", "content": system_prompt}]
        user_msg: dict = {"role": "user", "content": user_prompt}
        if images:
            user_msg["images"] = images
        messages.append(user_msg)

        response = await self.client.chat(
            model=model,
            messages=messages,
            format=response_schema.model_json_schema(),
            options={"temperature": temperature},
        )
        return response_schema.model_validate_json(response.message.content)

    async def generate_json(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict,
        images: Optional[List[bytes]] = None,
        temperature: float = 0.1,
    ) -> dict:
        """Like generate_structured but takes a raw JSON schema (allows dynamic enums)."""
        messages = [{"role": "system", "content": system_prompt}]
        user_msg: dict = {"role": "user", "content": user_prompt}
        if images:
            user_msg["images"] = images
        messages.append(user_msg)
        response = await self.client.chat(
            model=model,
            messages=messages,
            format=json_schema,
            options={"temperature": temperature},
        )
        return json.loads(response.message.content)

    async def generate_text(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        images: Optional[List[bytes]] = None,
        temperature: float = 0.3,
        options: Optional[dict] = None,
    ) -> str:
        messages = [{"role": "system", "content": system_prompt}]
        user_msg: dict = {"role": "user", "content": user_prompt}
        if images:
            user_msg["images"] = images
        messages.append(user_msg)

        response = await self.client.chat(
            model=model,
            messages=messages,
            options={"temperature": temperature, **(options or {})},
        )
        return response.message.content