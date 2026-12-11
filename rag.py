from openai import OpenAI 
from dotenv import load_dotenv
import os
from retriever import load_documents
from test_embedding import create_embedding
from similarity import cosine_similarity
documents=load_documents()
document_embeddings={}
for filename,content in documents.items():
    document_embeddings[filename]=create_embedding(
        content
    )
load_dotenv()
 
client = OpenAI(
     base_url=os.getenv("BASE_URL"),
     api_key=os.getenv("API_KEY")
)
 
print("=" * 40)
print("     My Assistant")
print("=" * 40)

while True:
    user_input = input("\nYou: ")
    if user_input.lower() == "quit":
        print("\nAI: Goodbye! Have a great day.")
        break
    question_embedding = create_embedding(user_input)
    scored_docs=[]
    for filename, embedding in document_embeddings.items():
        score = cosine_similarity(
           question_embedding,
           embedding
        )
        score_docs.append((score,filename))
    scored_docs.sort(reverse=True)
    top_documents=scored_docs[:2]
    context=f""
    for score,fiename in top_documents:
        context += f"\nDocument: {filename}\n"
        context += document [filename]
        context += "\n\n"

    prompt = f"""
    Answer the question using only the following information.
    Context:
    {context}
    Question:
    {user_input}
    """

    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("\nAI:", response.choices[0].message.content)
