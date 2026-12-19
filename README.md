# I want to build a Retrieval-Argumented Generation 
I will build full pipeline RAG with langchain

knowledge base --chunking --> chunk --send--> embedding model -- vector --> vector database 
                                                    ^                           ^   |
                                                    |                           |   |
User --------------------------Query--------------->|-------vector Of query---->|   |
|                                                   |                           |   |
|<-------------Respone-----------LLM------------------Prompt(context+query)<--------|



