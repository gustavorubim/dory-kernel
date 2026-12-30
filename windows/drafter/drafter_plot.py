"""drafter_plot.py : the champion's network as a picture for a phone, phone/9_drafter.png"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt; from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import climb as C
INK,SOFT="#1f2430","#5b6270"; BLUE,GREEN,ORANGE,GREY=("#e4effc","#257de0"),("#dcf5ee","#00897b"),("#fdeadd","#d9480f"),("#f1f2f5","#8b919d"); plt.rcParams.update({"font.family":"Segoe UI","text.color":INK})
f,a=plt.subplots(figsize=(9,15.6)); a.set_xlim(0,90); a.set_ylim(0,156); a.axis("off"); f.subplots_adjust(0,0,1,1)
def box(x,y,w,h,title,text="",c=BLUE,size=16):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=1.6",fc=c[0],ec=c[1],lw=1.8))
    n=text.count("\n")+1 if text else 0; mid=y+h/2; top=mid+(n*1.45 if n else 0)
    a.text(x+w/2,top,title,ha="center",va="center",fontsize=size,fontweight="bold")
    if text: a.text(x+w/2,top-2.3,text,ha="center",va="top",fontsize=12.5,color=SOFT,linespacing=1.35)
def arrow(p,q,c=SOFT,bend=0,style="-|>"): a.add_patch(FancyArrowPatch(p,q,arrowstyle=style,mutation_scale=17,lw=2,color=c,connectionstyle=f"arc3,rad={bend}",shrinkA=0,shrinkB=0))
a.text(5,150.5,"Our drafter: the network that guesses",fontsize=21,fontweight="bold"); a.text(5,146.3,"30 million numbers, 34 MB of the engine's 2.84 GB.",fontsize=12.5,color=SOFT)
box(5,129,38,13,"Large model","its thoughts at 3 places,\n3 × 3,072 numbers",GREY); box(49,129,34,13,"Last word","one of the 18,072 words\nthat the model uses most",GREY)
box(5,113,38,10.5,"Shrink","9,216 → 512 numbers"); box(49,113,34,10.5,"Word table","512 numbers per word")
arrow((24,129),(24,123.8)); arrow((66,129),(66,123.8)); box(35,102.5,20,6.5,"Add","",BLUE); arrow((24,113),(37,109.2)); arrow((66,113),(53,109.2))
arrow((45,102.5),(45,98.2))
a.add_patch(FancyBboxPatch((9,55),72,43,boxstyle="round,pad=0,rounding_size=2",fc="none",ec="#00897b",lw=1.8,ls=(0,(5,3)))); a.text(12,93.7,"Two layers, one after the other",fontsize=14,fontweight="bold",color="#00695c")
box(15,77,60,13.5,"Look back","attention with 8 heads over its notes\non the last 508 words",GREEN); arrow((45,77),(45,73.2)); box(15,59,60,14,"Think","512 → 2,048 → 512 numbers,\nonly the positive ones, squared",GREEN)
arrow((45,55),(45,49.7)); box(15,38,60,11.5,"Score every word","one score for each of the 18,072 words"); arrow((45,38),(45,32.7)); box(15,21,60,11.5,"The guess","the word with the best score, and how sure it is",ORANGE)
a.plot([75,86,86],[26.7,26.7,105.7],color=ORANGE[1],lw=2.2,solid_joinstyle="round"); arrow((86,105.7),(55.4,105.7),ORANGE[1])
a.text(87.9,66,"for the next guess: the guessed word and all its thoughts",rotation=90,va="center",ha="center",fontsize=12.5,color=ORANGE[1])
a.text(5,14.3,"It goes round three times, once for each guess, or up to seven with long blocks.",fontsize=13); a.text(5,10.6,"Then the large model checks all guesses in a single pass and keeps the right ones.",fontsize=13); a.text(5,6.9,"So a wrong guess only costs time. It never changes the text.",fontsize=13)
f.savefig(C.A/"phone/9_drafter.png",dpi=120)
