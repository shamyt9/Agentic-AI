"""News Article → [Parallel: Extract Key Points, Sentiment Analysis, Topic Detection] 
           → Merge → [Summarize → Translate (Hindi/Tamil/Telugu)]"""
           
import os
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph , START, END
from dotenv import load_dotenv
from typing import TypedDict, Annotated

load_dotenv()
llm=ChatGroq(model="llama-3.3-70b-versatile",temperature=0.7)

def reducer(existing:dict,newOutput:dict)->dict:
  if existing is None:
    return newOutput
  return {**existing,**newOutput}

class blueprint(TypedDict):
  raw_text:str
  analysis:Annotated[dict[str,str],reducer]
  script:str
  hindi_script:str
  tamil_script:str
  telugu_script:str
  


def extract_keyPoints(state:blueprint):
  print("Agent-1: Extracting Key Points \n\n")
  prompt=("Here is a revised prompt that inherently includes all the required elements (role, task, context, format, constraints) without explicitly  labeling them as headings—they are woven naturally into the instruction."
  "Assume the role of a seasoned news editor responsible for briefing senior executives on breaking developments. Your sole task is to meticulously extract and condense the most vital information from the provided news article, capturing the central event, key players, critical data points, and any stated or implied repercussions."
  "In your response, structure the output as a series of concise, standalone bullet points, with each point delivering one complete and impactful piece of intelligence. You must exclude all subjective commentary, speculative content, secondary background details, and repetitive phrasing; focus exclusively on verifiable facts and direct quotations that carry significant weight."
  "The final deliverable should be so streamlined that an executive pressed for time can instantly comprehend the article's full significance in under a minute, relying solely on your extracted points without needing to consult the original text."
  f"Text: \n{state['raw_text']}")
  response=llm.invoke(prompt)
  
  keyPoints=response.content.strip()
  return {"analysis":{"Key_Points":keyPoints}}


# Sentiment Analysis Node

def sentiment_analysis(state:blueprint):
  print("Agent-2: Analysing Sentiments \n\n")
  prompt=("Act as a professional sentiment analyst. Your task is to evaluate the emotional tone of the given news article. Analyze the overall polarity—positive, negative, or neutral—along with the intensity of that sentiment, and identify any tonal shifts across different sections. Base your assessment purely on linguistic cues such as word choice, framing, and quoted sources. Structure your response as follows: first, state the overall sentiment classification with a confidence score; second, provide 2–3 brief evidence points with specific phrases from the text; and third, note any mixed or contradictory tones present. Avoid personal bias or speculation—stick strictly to what the text conveys. Keep the entire analysis under 150 words while ensuring it is actionable and clear."
  f"Text: \n{state['raw_text']}")
  response=llm.invoke(prompt)
  
  sentiment=response.content.strip()
  return {"analysis":{"sentiment_analysis":sentiment}}


def topic_detection(state:blueprint):
  print("Agent-3: Detecting Topics \n\n")
  prompt=("Act as a topic identification specialist. Your task is to analyze the given news article and detect the primary subject matter along with any significant sub-topics discussed. Examine the text for recurring themes, key terminology, named entities, and conceptual clusters that reveal what the article is fundamentally about. Structure your response as a clear hierarchy: first, state the overarching main topic in one concise sentence; second, list 3–5 relevant sub-topics or thematic categories in bullet points; and third, assign a relevance weight or percentage to each sub-topic based on how much of the article it occupies. Avoid superficial keyword matching—focus instead on the deeper thematic substance and contextual meaning. Ensure your detection is precise, comprehensive, and free from extraneous details, keeping the entire output under 120 words."
  f"Text: \n{state['raw_text']}")
  response=llm.invoke(prompt)
  
  topic=response.content.strip()
  return {"analysis":{"topic_detected":topic}}


def script_generation(state:blueprint):
  print("Agent-4: Generating Script \n\n")
  prompt = (f"Act as a professional scriptwriter. Your task is to synthesize the provided keypoints, "
          f"sentiment analysis, and topic detection into a compelling, well-structured script. "
          f"Use the keypoints as your factual backbone, the sentiment to shape the emotional tone "
          f"and delivery style, and the topic to establish the overarching theme and focus. "
          f"Structure the script with a clear beginning that hooks the audience and introduces the topic, "
          f"a middle that elaborates on the keypoints while maintaining the identified emotional tone, "
          f"and an end that delivers a strong conclusion or call-to-action. "
          f"Incorporate the sentiment cues naturally into the language, pacing, and emphasis throughout. "
          f"The script should be suitable for a 2-minute spoken presentation and formatted with clear "
          f"speaker cues or visual notes where appropriate. Avoid introducing new facts not present in "
          f"the keypoints and ensure the final output flows conversationally while remaining faithful to "
          f"the source material. Keep the total script under 300 words.\n\n"
          
          f"Key Points:\n{state.get('analysis', {}).get('Key_Points', 'Not available')}\n\n"
          
          f"Sentiment Analysis:\n{state.get('analysis', {}).get('sentiment_analysis', 'Not available')}\n\n"
          
          f"Topic Detection:\n{state.get('analysis', {}).get('topic_detected', 'Not available')}")
  response=llm.invoke(prompt)
  
  script=response.content.strip()
  return {"script":script}

def translation(state:blueprint):
  print("Agent-5: Translating Script \n\n")
  prompt = ("Act as a Hindi script localizer. Your task is to translate and adapt the given English script into fluent, natural-sounding Hindi while preserving the original keypoints, sentiment, and topic. Ensure the tone matches the identified sentiment—whether formal, emotional, or conversational—and use culturally appropriate expressions where needed. Structure the Hindi script with a clear introduction, body, and conclusion, formatted with speaker cues or visual notes. Avoid literal translations; instead, focus on conveying meaning naturally for a Hindi-speaking audience. Keep the final output under 300 words and suitable for a 2-minute spoken presentation."
  f"Script: \n {state['script']}")
  response1=llm.invoke(prompt)
  
  
  prompt = ("Act as a Tamil script localizer. Your task is to translate and adapt the given English script into fluent, natural-sounding Tamil while preserving the original keypoints, sentiment, and topic. Ensure the tone aligns with the identified sentiment—whether formal, emotional, or conversational—and incorporate culturally relevant phrasing where appropriate. Structure the Tamil script with a clear opening, middle, and closing, formatted with speaker cues or visual notes. Prioritize natural expression over word-for-word translation to ensure authenticity for a Tamil-speaking audience. Keep the final output under 300 words and suitable for a 2-minute spoken presentation."
  f"Script: \n {state['script']}")
  response2=llm.invoke(prompt)
  
  
  prompt = ("Act as a Telugu script localizer. Your task is to translate and adapt the given English script into fluent, natural-sounding Telugu while preserving the original keypoints, sentiment, and topic. Ensure the tone reflects the identified sentiment—whether formal, emotional, or conversational—and use culturally resonant expressions where suitable. Structure the Telugu script with a distinct beginning, body, and end, formatted with speaker cues or visual notes. Avoid mechanical translation; focus instead on delivering a smooth, engaging narrative for a Telugu-speaking audience. Keep the final output under 300 words and suitable for a 2-minute spoken presentation."
  f"Script: \n {state['script']}")
  response3=llm.invoke(prompt)
  
  hindiScript=response1.content.strip()
  tamilScript=response2.content.strip()
  teluguScript=response3.content.strip()
  return {"hindi_script":hindiScript,"tamil_script":tamilScript,"telugu_script":teluguScript}
  
builder=StateGraph(blueprint)

# ADDING NODES

builder.add_node("extract_keyPoints",extract_keyPoints)
builder.add_node("sentiment_analysis",sentiment_analysis)
builder.add_node("topic_detection",topic_detection)
builder.add_node("script_generation",script_generation)
builder.add_node("translation",translation)

# adding edges

builder.add_edge(START,"extract_keyPoints")
builder.add_edge(START,"sentiment_analysis")
builder.add_edge(START,"topic_detection")

builder.add_edge("extract_keyPoints","script_generation")
builder.add_edge("sentiment_analysis","script_generation")
builder.add_edge("topic_detection","script_generation")

builder.add_edge("script_generation","translation")

app=builder.compile()

sample_text="""India successfully launched its Chandrayaan-3 mission to the Moon's south pole today.
The spacecraft lifted off from Sriharikota at 2:35 PM IST. Scientists at ISRO
celebrated as the rocket entered orbit successfully. This mission aims to study
water ice and lunar geology. Prime Minister Modi congratulated the team on this
historic achievement."""

initial_state={
  "raw_text":sample_text,
  "analysis":{}
}

final = app.invoke(initial_state)

print("\n\n========== FINAL OUTPUT ==========\n")
print("📌 Key Points:", final.get('analysis', {}).get('Key_Points', 'N/A'))
print("\n📊 Sentiment:", final.get('analysis', {}).get('sentiment_analysis', 'N/A'))
print("\n📚 Topics:", final.get('analysis', {}).get('topic_detected', 'N/A'))
print("\n📝 English Script:", final.get('script', 'N/A'))
print("\n🇮🇳 Hindi Script:", final.get('hindi_script', 'N/A'))
print("\n🇮🇳 Tamil Script:", final.get('tamil_script', 'N/A'))
print("\n🇮🇳 Telugu Script:", final.get('telugu_script', 'N/A'))




