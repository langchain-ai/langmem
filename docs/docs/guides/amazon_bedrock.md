---
title: Use Amazon Bedrock with LangMem
---

# Use Amazon Bedrock with LangMem

Install the optional LangChain AWS integration and select a region where you
can invoke a model with tool support.

```bash
pip install -U "langmem[aws]"
export AWS_REGION=us-east-1
export AWS_DEFAULT_REGION="$AWS_REGION"
```

Configure credentials through the [AWS SDK credential chain](https://boto3.amazonaws.com/v1/documentation/api/latest/guide/credentials.html).
For example, set `AWS_PROFILE` to an existing profile or use the role assigned
to your workload. If you use a profile, leave `AWS_BEARER_TOKEN_BEDROCK`
unset to avoid selecting a Bedrock API key instead. Set both region variables
to the same value so an existing `AWS_REGION` cannot redirect the call to a
different region. Both examples send data to Bedrock and incur inference
charges. Each uses a US cross-Region inference profile.
Replace it with an ID your account can invoke.

## Extract and store a memory

```python skip
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore
from langmem import create_memory_store_manager
from pydantic import BaseModel


class Preference(BaseModel):
    """Remember the user's favorite color."""

    color: str


store = InMemoryStore()
manager = create_memory_store_manager(
    "bedrock_converse:us.amazon.nova-lite-v1:0",
    schemas=[Preference],
    store=store,
    namespace=("preferences",),
    query_limit=0,
)
message = HumanMessage(content="My favorite color is teal.")
manager.invoke({"messages": [message], "max_steps": 1})
print([item.value for item in store.search(("preferences",))])
```

The `bedrock_converse:` prefix selects LangChain's
[ChatBedrockConverse](https://docs.langchain.com/oss/python/integrations/chat/bedrock)
adapter. Keep the entire model ID after the prefix, including `:0`.
You can also pass a configured `ChatBedrockConverse` or `ChatBedrock` instance
as the first argument. `query_limit=0` skips similarity search for this
first insertion. Configure embeddings separately for semantic search.

## Optimize a prompt

For [prompt optimization](optimize_memory_prompt.md), choose a model that
can return structured output. This example uses Claude through `ChatBedrock`
and sends a synthetic conversation summary to AWS.

```python skip
from langchain_aws import ChatBedrock
from langmem import create_prompt_optimizer

model = ChatBedrock(model_id="us.anthropic.claude-haiku-4-5-20251001-v1:0")
optimizer = create_prompt_optimizer(model, kind="prompt_memory")
print(
    optimizer.invoke(
        {
            "prompt": "Always provide a concise answer.",
            "trajectories": "The user asked for kilometres. The reply used miles. Use metric units.",
        }
    )
)
```

To run the offline extraction test from the repository, use
`uv run --extra aws pytest tests/test_bedrock.py`. The test replaces the
AWS request with a synthetic Converse tool response.
