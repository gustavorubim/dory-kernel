"""Many different prompts to learn from, none of them from the benchmark. -> build/batch/prompts.bin, prompts.txt"""
import pathlib, random, ast, glob, os, re, json, html, sys, numpy as np
from tokenizers import Tokenizer
R=pathlib.Path(__file__).resolve().parents[2].as_posix(); random.seed(7)
old=[l.strip() for l in open(R+"/mac/src/guess_prompts.txt",encoding="utf-8") if l.strip()]
T="""volcanoes|the French Revolution|quantum computing|sourdough|chess openings|glaciers|the stock market|jazz|photosynthesis|electric cars|the Silk Road|origami|black tea|earthquakes|inflation|vaccines|Roman roads|octopuses|solar panels|sleep|migraines|the Moon landing|coral reefs|marathon training|knitting|public speaking|the Renaissance|bacteria|tides|bees|cloud storage|gardening in shade|the Ottoman Empire|penguins|recycling|meditation|nuclear fusion|street photography|opera|mortgages|tropical storms|the immune system|typography|railways|cheese making|dinosaurs|freelancing|the Cold War|fermentation|whales|bilingual children|rivers|budgeting|digital privacy|the printing press|mushrooms|yoga|satellites|wine|gravity|desert plants|the Vikings|houseplants|caffeine|hiking boots|city planning|lightning|public libraries|olive oil|language learning|probiotics|wind turbines|the human eye|castles|bird migration|comets|electric guitars|allergies|tea ceremonies|the Olympic Games|podcasts|remote work|salt|insomnia|bridges|compost|ancient Egypt|snowflakes|bicycles|3D printing|the ozone layer|stoicism|cats|dreams|air conditioning|noise pollution|fonts|batteries|hibernation|democracy|cartoons|the periodic table|umbrellas|bread ovens|mountain rescue|rice farming|laughter|coins|maps|tattoos|the Great Barrier Reef|sailing|supply chains|soap|perfume|time zones|calendars|sharks|clay pots|encryption|spiders|blood pressure|passwords|rainbows|zoos|the Black Death|minimalism|ballet|robots in surgery|fast fashion|hurricanes|school uniforms|DNA|magnets|wolves|antibiotics|the Berlin Wall|dictionaries|subways|board games|sugar|lighthouses|avalanches|video game music|submarines|credit scores|museums|tomatoes|steam engines|paper|elections|vitamins|kites|marble|fireworks|saffron|glass|wildfires|beavers|silk|the Eiffel Tower|chocolate|tuning a piano|poker odds|optical illusions|cement|whistles|potatoes|horse riding|haiku|dams|orchids|leap years|tractors|cinnamon|pottery|neon signs|the Amazon rainforest|mirrors|cork|rust on iron|cochlear implants|airships|trade unions|geysers|yeast|hot air balloons|pencils""".split("|")
F="""What is the history of {}?|Explain {} to a ten year old.|What are the pros and cons of {}?|Write a short story in which {} play an important part.|I know nothing about {}. Where should I start?|Give me five facts about {} that most people don't know.|Write a poem about {}.|How do {} affect everyday life?|What myths about {} should I stop believing?|Write a quiz with six questions about {}, with answers.|Compare how {} were seen a hundred years ago and today.|Write a dialogue between two friends who disagree about {}.|Summarise what matters about {} in three sentences.|What would happen if there were no more {}?|Why are people so interested in {}?|Prepare a lesson plan about {} for a class of 14 year olds.|Write an opening paragraph for an essay on {}.|What questions about {} are still open?|Make a table of the main terms to know about {}.|How would you explain {} to someone from the year 1500?|What equipment or background do I need to get into {}?|Write a social media post about {}.|What are the most common mistakes beginners make with {}?|Is it true that {} are overrated? Argue both sides.|Write a letter to a museum that proposes an exhibition about {}.|What does science say about {}?|Which books or films about {} would you recommend, and why?|Give me an outline for a ten minute talk about {}.|How do {} work?|Describe {} without using the word itself.""".split("|")
S="""My neighbour plays loud music at night. How do I bring it up politely?|I have an egg, spinach, rice and half an onion. What can I cook?|Should I rent or buy a flat?|How do I ask my manager for more time on a project?|Give me a packing list for a week of camping in the rain.|My sourdough starter smells of acetone. What now?|What gift suits a colleague who is retiring?|How do I get red wine out of a carpet?|I keep putting things off. What can I try this week?|Draft an apology to a customer whose order arrived broken.|Plan a birthday party for a six year old who loves dinosaurs.|How do I learn to touch type?|What should I check before I buy a used car?|My cat stopped using the litter tray. Why?|Write a polite reminder about an unpaid invoice.|Suggest a weekly workout plan without equipment.|How can I make my presentation less boring?|Which houseplants survive a dark room?|Help me word a wedding toast for my sister.|I have two job offers. How should I choose between them?|How long can cooked rice stay in the fridge?|Write a cover letter for a junior data analyst.|What do I say to a friend whose father died?|How can I sleep better during a heat wave?|What is a fair way to split chores between three flatmates?""".split("|")
CODE="""checks whether a string is a palindrome|finds the longest common prefix of a list of strings|computes the n-th Fibonacci number|sorts a list with merge sort|sorts an array with quicksort|counts the words in a text file|validates an email address|flattens a nested list|finds two numbers that add up to a target|converts a binary string to an integer|computes the greatest common divisor|rotates a matrix by 90 degrees|implements a stack with a minimum operation|implements a queue with two stacks|detects a cycle in a linked list|performs a binary search|generates all permutations of a string|removes duplicates and keeps the order|parses a CSV line with quotes|computes the edit distance of two words|finds the k largest elements|checks whether two words are anagrams|traverses a binary tree level by level|inserts into a binary search tree|computes a moving average|formats a number with thousands separators|finds prime numbers up to n|solves the N queens problem|implements an LRU cache|compresses a string with run-length encoding|evaluates an expression in reverse Polish notation|merges overlapping intervals|finds the shortest path in a grid|retries a request with exponential backoff|reads a configuration file|limits how often a function is called|converts Celsius to Fahrenheit|groups items by a key|computes the median of a stream|checks whether brackets are balanced|transposes a matrix|finds the first missing positive integer|splits a list into chunks|draws a triangle of stars|converts an integer to a Roman numeral|shuffles an array fairly|computes the power set|implements a trie|downloads several pages at the same time|calculates a checksum of a file""".split("|")
LANG="Python|JavaScript|C|C++|Rust|Go|Java|Ruby|TypeScript|Swift|Kotlin|C#|PHP|Haskell|Bash|Lua".split("|")
CF="""Write a {l} function that {t}.|Write a {l} program that {t}, with comments.|How would you write a {l} function that {t}? Explain the running time.|Show me a short {l} example that {t}.|I need a {l} function that {t}. Handle the edge cases.|Write a {l} function that {t} and three unit tests for it.""".split("|")
r=random.randint
def math():
    a,b,c,n=r(2,20),r(2,30),r(3,60),r(10,900)
    return random.choice([f"What is {a*7+b} times {c}?",f"A train travels {n} km in {a} hours. How fast is it, and how far does it get in {b} hours?",f"Solve {a}x + {b} = {c}.",f"Solve x^2 - {a+b}x + {a*b} = 0.",
    f"How many ways are there to choose {r(2,5)} people from a group of {r(6,15)}?",f"What is the sum of the first {n} positive integers?",f"Find the greatest common divisor of {n*a} and {n*b}.",f"What is the remainder when {a}^{b} is divided by {r(3,19)}?",
    f"A rectangle has a perimeter of {2*(a+b)} and an area of {a*b}. What are its sides?",f"Two dice are thrown. What is the probability that the sum is {r(3,11)}?",f"Find the derivative of {a}x^{r(2,6)} - {b}x^2 + {c}.",f"Integrate {a}x^{r(1,5)} + {b} from 0 to {r(1,5)}.",
    f"How many multiples of {a} are there between {c} and {c+n}?",f"A shop gives {r(5,60)}% off a coat that costs {n} euros. What does it cost now?",f"{a} workers build a wall in {b} days. How long do {a+r(1,9)} workers need?",f"What is the {r(5,40)}th term of the sequence {a}, {a+b}, {a+2*b}, ...?",
    f"Prove that the sum of {random.choice(['two odd numbers is even','three consecutive integers is divisible by 3','the first n odd numbers is n squared'])}.",f"An investment of {n*10} dollars grows by {r(1,12)}% a year. What is it worth after {r(2,20)} years?",
    f"A bag holds {a} red and {b} blue balls. Two are drawn without replacement. What is the probability that both are red?",f"Convert {n} from base 10 to base {r(2,9)}.",f"Find all integer solutions of {a}x + {b}y = {c}.",f"What is the area of a circle whose circumference is {n} cm?",
    f"Anna is {a} years older than Ben. In {r(2,9)} years she will be twice as old as Ben. How old are they?",f"How many digits does {a}^{n} have?",f"What is the largest prime factor of {n*a+b}?",f"Simplify the square root of {a*a*b}.",f"A coin is tossed {r(3,10)} times. How likely are exactly {r(1,3)} heads?",
    f"Evaluate the determinant of the matrix [[{a}, {b}], [{c}, {r(1,40)}]].",f"The angles of a triangle are in the ratio {r(1,4)}:{r(2,5)}:{r(3,7)}. Find them.",f"How many numbers from 1 to {n} contain the digit {r(1,9)}?"])
funcs=[]
for f in sorted(glob.glob(os.path.dirname(os.__file__)+"/*.py")):
    src=open(f,encoding="utf-8",errors="ignore").read()
    try: tree=ast.parse(src)
    except Exception: continue
    for n in ast.walk(tree):
        if isinstance(n,ast.FunctionDef):
            s=ast.get_source_segment(src,n) or ""
            pad=len(s.split("\n")[1])-len(s.split("\n")[1].lstrip()) if "\n" in s else 0
            if 150<len(s)<900: funcs.append("\n".join([s.split("\n")[0]]+[x[max(0,n.col_offset):] for x in s.split("\n")[1:]]))
def bug(s):
    swaps=[("<=","<"),(" < "," <= "),(" + 1"," - 1"),("+= 1","-= 1"),(" and "," or "),("True","False"),(" is None"," is not None"),(" == "," != "),("not ",""),("[0]","[1]"),(" > "," >= ")]
    random.shuffle(swaps)
    for a,b in swaps:
        if a in s.split("\n",1)[-1]:
            h,t=s.split("\n",1); return h+"\n"+t.replace(a,b,1)
    return s
CQ=["What does this function do?","Explain this code line by line.","Rewrite this function so that it is easier to read.","Write unit tests for this function.","Add type hints and a docstring to this function.","Are there any problems with this function?","Translate this function to {l}.","How could this function be faster?"]
BQ=["This function returns the wrong result. Find the bug and fix it.","There is a mistake in this code. Where is it?","A test fails since I changed this function. What is wrong with it?","Fix this function."]
def code():
    s=random.choice(funcs)
    if random.random()<.5: return random.choice(BQ)+"\n```python\n"+bug(s)+"\n```"
    q=random.choice(CQ).format(l=random.choice(LANG[1:])); return q+"\n```python\n"+s+"\n```"
paras=[]
for f in glob.glob("C:/Program Files/Git/mingw64/share/doc/git-doc/**/*.html",recursive=True):
    for p in re.findall(r"<p>(.*?)</p>",open(f,encoding="utf-8",errors="ignore").read(),re.S):
        p=html.unescape(re.sub(r"<.*?>","",p)).strip().replace("\n"," ")
        if 120<len(p)<700: paras.append(p)
LQ=["Summarise this text in two sentences:","What are the main points here?","Explain this in simpler words:","Which part of this matters most, and why?","Turn this into a short list:","What questions does this text leave open?","Rewrite this for beginners:","Give this text a title and a one line summary:"]
def text():
    i=r(0,len(paras)-4); body="\n\n".join(paras[i:i+r(1,3)])[:1200]
    q=random.choice(LQ); return q+"\n\n"+body if random.random()<.6 else body+"\n\n"+q.rstrip(":")
new=[f.format(t) for f in F for t in T]; random.shuffle(new); new=new[:2600]
cod=[f.format(l=l,t=t) for f in CF for l in LANG for t in CODE]; random.shuffle(cod); cod=cod[:1300]
P=list(dict.fromkeys(old+S+new+cod+[math() for _ in range(1700)]+[code() for _ in range(1500)]+[text() for _ in range(900)])); random.shuffle(P)
tok=Tokenizer.from_file(R+"/models/Dory2.0-4B-NVFP4/tokenizer.json")
E=lambda q: tok.encode(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n",add_special_tokens=False).ids
B=json.load(open(R+"/bench/prompts.json")); bench=[q["ids"] for k in B if isinstance(B[k],list) for q in B[k] if isinstance(q,dict)]
said=set(map(tuple,bench)); out=[]; 
q0=B["speed"][0]["ids"]; print("format like the benchmark's:",E("x")[:3]==q0[:3],E("x")[-7:]==q0[-7:])
for q in P:
    e=E(q)
    if tuple(e) not in said and len(e)<330: out.append(e)
with open(R+"/build/batch/prompts.bin","wb") as f:
    for e in out: f.write(np.array([len(e)]+e,"<i4").tobytes())
print(len(out),"prompts,",sum(map(len,out))//len(out),"tokens on average;",len(funcs),"functions,",len(paras),"paragraphs")
