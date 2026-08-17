import os
from typing import TypedDict


# OUR WORKFLOW: RAW INPUT ----> FIX TONE AND GRAMMAR -----> GENERATE SCRIPT ------> CONVERT TO HINGLISH -----> GIVE OUTPUT 


# First we create the state

class pipeline_state(TypedDict):
  raw_input: str
  edited_text: str
  script_text: str
  final_output: str
  
from langchain_groq import ChatGroq
from dotenv import load_dotenv
  
load_dotenv()
  
LLM=ChatGroq(model="llama-3.3-70b-versatile",temperature=0.7)
  
def editor_node(state:pipeline_state)-> dict:
    """Stage 1: Clean ups grammar, removes typos, and refine the tone"""
    print("\n\n Cleaning raw scripts \n\n")
    prompt=("Your are an expert copy editor.Clean up the following raw text."
            "Fix any grammatical errors, spelling mistakes and smooth out the transition flow."
            "While keeping the core message intent.Return only the edited text \n\n\n"
            f"TEXT:\n{state['raw_input']}"
    )
    response=LLM.invoke(prompt)
    return {"edited_text":response.content.strip()}
  
def scriptwriter_node(state:pipeline_state)-> dict:
    """Stage 2: converts into engaging video scripts"""
    print("\n\n EXECUTING SCRIPT WRITING PROCESS \n\n")
    prompt = (
       "You are a charismatic YouTube content creator. Take this edited text and transform"
       "it into a highly engaging, punchy, conversational video script hook. Make it sound"
       "like a real person speaking passionately. Return only the script content.\n\n"
       f"Edited Text:\n{state['edited_text']}"
    )
    response=LLM.invoke(prompt)
    return {"script_text":response.content.strip()}
  
  
def translator_node(state:pipeline_state)-> dict:
    """Stage 3: Translates the script into indian local hinglish language."""
    print("\n\n Translating the script to hinglish \n\n")
    prompt = ( 
              "You are an expert content localizer for the Indian market. Take the following script"
               "and convert it into natural, flowing 'Hinglish'. Do not simply translate it sentence-by-sequence"
               "or repeat information. Alternating comfortably between Hindi and English phrases just Like "
               "an intellectual tech educator would speak naturally on a live stream. Keep the energy high"
               "Return only the final Hinglish text. \n\n"
               f"Script:\n{state['script_text' ]}"
    )
    response=LLM.invoke(prompt)
    return {"final_output":response.content.strip()}
    
  
from langgraph.graph import StateGraph, START, END
graph=StateGraph(pipeline_state)
graph.add_node("editor",editor_node)
graph.add_node("scriptwriter",scriptwriter_node)
graph.add_node("translator",translator_node)
graph.add_edge(START,"editor")
graph.add_edge("editor","scriptwriter")
graph.add_edge("scriptwriter","translator")
graph.add_edge("scriptwriter",END)
  
app=graph.compile()
result=app.invoke({
    "raw_input":"TITLE: My Honest Thoughts on Mornings SCENE START Visual: You, looking tired, holding a coffee mug. Maybe in a kitchen or just waking up.Audio: Okay, so, I’m gonna say it. I don't get morning people. Like, who actually jumps out of bed happy? It's 6 AM and your alarm goes off and your just like Yay! Time to be alive! No. That is a lie. You are a lier. I snoozed my alarm like, four times today. Maybe five. I lost count after the third one. My brain feels like it’s full of cotton candy, but like, the sticky kind that gets everywhere. Ugh. And then you gotta make coffee. But you’re so tired you almost put the coffee grounds in the fridge and the milk in the cupboard. I literally did that last week. It was a disaster. I was so mad. Honestly, I think mornings are just a test. A test to see if you can function like a normal human being before you've had your caffiene. I am failing that test. I am getting a solid F. But... this coffee is good. So, maybe mornings aren't totally the worst thing ever. Maybe just like, 90% the worst. Yeah, that sounds about right. Okay, I'm gonna try and be a person now. Wish me luck. SCENE END" 
  }
)

print("\n\n RESULT \n\n")
print(result['final_output'])


  