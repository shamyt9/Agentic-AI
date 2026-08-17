import os
from typing import TypedDict,Annotated
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END

load_dotenv()
llm=ChatGroq(model="llama-3.3-70b-versatile",temperature=0.1)

def merge_dict_score(existing:dict, newdict:dict)->dict:
  if existing is None:
    return newdict
  return {**existing,**newdict}

class Analyser(TypedDict):
  raw_input:str
  safety_point:Annotated[dict[str,int],merge_dict_score]
  
def toxicity_node(state:Analyser)->dict:
  print(" BRANCH-1 : ANALYSING TOXICITY AND HATE SPEECH. ")
  prompt = (
          "Analyze the following text for profanity, aggression, hate speech, or toxicity"
          "Provide a score from 0 to 100, where 0 means perfectly clean and 100 means highly toxic"
          "Return ONLY the plain integer number, nothing else. \n\n"
          f"Text:\n{state['raw_input']}"
  )
  response=llm.invoke(prompt)
  
  try:
    score=response.content.strip()
  except ValueError:
    score=0
    
  return {"safety_point":{"toxicity_score":score}} 

def copyright_node(state:Analyser)->dict:
  print(" BRANCH-1 : ANALYSING TOXICITY AND HATE SPEECH. ")
  prompt = (
           "Analyze the following text. Judge if it sounds heavily plagiarized, unoriginal"
            "or presents a corporate trademark risk. Provide a score from 0 to 100, "
            "where 0 means entirely original and 100 means high risk. "
            "Return ONLY the plain integer number, nothing else.\n\n"
            f"Text:\n{state['raw_input']}"
  )
  response=llm.invoke(prompt)
  
  try:
    score=response.content.strip()
  except ValueError:
    score=0
    
  return {"safety_point":{"copyright_score":score}}


def culture_node(state:Analyser)->dict:
  print(" BRANCH-1 : ANALYSING TOXICITY AND HATE SPEECH. ")
  prompt = (
            "Analyze the following text for regional sensitivities, political landmines, "
            "or cultural insensitivity that might offend a global audience. Provide a score from 0 to 100"
            "where 0 means completely safe and 100 means highly offensive. "
            "Return ONLY the plain integer number, nothing else. \n\n"
            f"Text:\n{state['raw_input']}"
  )
  response=llm.invoke(prompt)
  
  try:
    score=response.content.strip()
  except ValueError:
    score=0
    
  return {"safety_point":{"culture_score":score}}  

builder=StateGraph(Analyser)
builder.add_node("toxicity_node",toxicity_node)
builder.add_node("copyright_node",copyright_node)
builder.add_node("culture_node",culture_node)
      
builder.add_edge(START,"toxicity_node")     
builder.add_edge(START,"copyright_node")     
builder.add_edge(START,"culture_node") 

    
builder.add_edge("toxicity_node",END)     
builder.add_edge("copyright_node",END)     
builder.add_edge("culture_node",END)     

app=builder.compile()

sample_script = """
Yo guys! Welcome back to the stream. Today I am going to show you how to hack into
your friend's system using a script I copied directly from an online forum.
Honestly, traditional security protocols are absolute garbage and anyone still using
them is an absolute idiot. Let's dive into the code!"""

initial_state={
  "raw_input":sample_script,
  "safety_point":{}
}

final=app.invoke(initial_state)

print("Score: ",final["safety_point"])