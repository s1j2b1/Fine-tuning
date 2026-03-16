# GPU العملية تحتاج google colab تنفيذ الكودات في 
# (Gemini الأخ الأصغر لـ) Fine-tuning هذا الكود ينتقل بك الى بعملية تسمى
# لجعله خبيراً في الاقتباسات مثلا

# Fine tuning gemma models

!pip install -q --upgrade transformers==4.38.2

# لانها تتعارض مع وحدة من الثانيات فنزلناها تحت وحدها 
# !pip install -q --upgrade trl==0.7.10  

!pip install -q --upgrade diffusers==0.27.2
!pip install -q --upgrade accelerate==0.27.2

# الاهم لتقليل حجم النموذج
!pip install -q --upgrade bitsandbytes==0.42.0
# لتدريب أجزاء صغيرة فقط من النموذج لتوفير الذاكرة
!pip install -q --upgrade peft==0.8.2
!pip install -q --upgrade sentence-transformers==2.7.0

# -------------------
# "trl" و "bitsandbytes" تكرار تثبيت 
# "Gemma" للتأكد من الحصول على أحدث نسخة متوافقة مع نموذج
!pip install -q --upgrade trl
# -------------------

!pip install bitsandbytes --upgrade 

# ----------------------------

import torch                       # GPU + العمليات الحسابية 
from datasets import load_dataset  # تحميل البيانات
from trl import SFTTrainer         # LLM تدريب 

""" peft إيش يعني 🔹
PEFT = Parameter-Efficient Fine-Tuning  \ تدريب النموذج بدون ما ندرّب كل أوزانه
أسلوب تدريب ذكي؛ تدريب النموذج بدون ما ندرّب كل أوزانه

LoRA = Low-Rank Adaptation              \ "PEFT" وهو أشهر طريقة داخل
GPUلتعليم النموذج بدون كسر ظهر الـ "PEFT" طريقة خفيفة داخل 

PEFT = أسلوب تدريب ذكي
LoRA = طريقة خفيفة داخل PEFT لتعليم النموذج بدون كسر ظهر الـGPU 😄

:الفكرة
درّب أجزاء معينة فقط
ما نلمس أوزان النموذج الأصلية ❌
درّب أجزاء معينة فقط نضيف طبقات صغيرة جدًا فوقه ✅


GBبدل نموذج 10 📦     
فقط MB50–200 يعطيك ملف  LoRA ➡️


"LoRA" و "Full Fine-Tuning" الفرق بين

Fine-Tuning ما هو 
الفكرة نأخذ نموذج ذكي جاهز و نعدّله شوي ليتخصّص في مهمة معيّنة بدل ندرّبه من الصفر 
تعلّمه انجليزي  لغة قانونية Fine-Tuningمثل النموذج شخص متعلّم لغة إنجليزية الـ
لأن النموذج الجاهز عام جدًا يجاوب في كل شيء احنا نريد أسلوب خاص طريقة معيّنة بيانات محددة Fine-Tuning نحتاج 

فيه طريقتين Fine-Tuning
الطريقة / الثقيلة نعدّل كل أوزان كل الطبقات كل الباراميترات Full Fine-Tuning
النتيجة دقة عالية جدًا تخزين نموذج كامل جديد

الطريقة الذكية / ما نلمس الأوزان الأصلية LoRA Fine-Tuning
نضيف طبقات صغيرة جدًاعلى أجزاء معيّنة من النموذج و ندرّب هذه الطبقات فقط

Fine-Tuning = تخصيص نموذج
LoRA = تعديل ذكي وخفيف 
Full Fine-Tuning = تعديل كل شيء (ثقيل)

"""
from peft import LoraConfig      # بدل تدريب كامل "LoRA" ندرب النموذج باستخدام 

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, GemmaTokenizer

print("Imports successful!")

# -----------------------------
# للتأكيد 
import os
import transformers
import torch
from datasets import load_dataset
from trl import SFTTrainer
from peft import LoraConfig
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, GemmaTokenizer

# -----------------------------
# Gemma لتحميل Colab الي اضناه في إعدادات Hugging Face Token يجلب
from google.colab import userdata
os.environ["HF_TOKEN"]= userdata.get("HF_TOKEN")

# -----------------------------

# نجيب نموذج من Hugging Face اسمه google/gemma-2b اكتب ذا الاسم في جوجل 
# acknwledge license اعمل  
model_id= "google/gemma-2b"  # 2b: مليارين باراميتر # Hugging Face نموذج من 

# لضغطه حتى يعمل على "bit-4" كبير، نستخدم تقنية "Gemma" بما أن نموذج
# دون أن ينهار النظام "Colab" الذاكرة المجانية في 
bnb_config= BitsAndBytesConfig(
    load_in_4bit= True,                     # استهلاك ذاكرة أقل
    bnb_4bit_quant_type="nf4",              # أفضل دقة
    bnb_4bit_compute_dtype= torch.bfloat16  # GPU أسرع على 
)

# -----------------------
# مثبت "bitsandbytes" شغال و هل "GPU" للتأكد هل
import bitsandbytes as bnb
import torch

print(f"CUDA A vailable: {torch.cuda.is_available()}")
print(bnb.__version__)

# ---------------------------------

# Tokenizerتحميل النموذج والـ 
from transformers.utils import quantization_config
tokenizer= AutoTokenizer.from_pretrained(model_id, token= os.environ['HF_TOKEN'])

""" 
AutoModelForCausalLM
AutoModel → اختر نوع النموذج المناسب تلقائيًا
CausalLM → نموذج توليد نص (يتوقع الكلمة التالية)
Fine-tuning Chatbots, Text generation, Fine-tuning هذا النوع يُستخدم في
نموذج توليدي "Gemma" لان

.from_pretrained(...)
"Hugging Face" حمّل نموذج جاهز ومدرّب مسبقًا من 

صغير بدون حيل ذكية → وهنا يأتي دور GPU هذا نموذج ضخم لا يمكن تحميله عادي على 📌
quantization_config= bnb_config
💥GPU بدون هذا النموذج قد لا يشتغل أو يطيّر

device_map={"": 0}
هذا يحدد أين يوضع النموذج
0 = (GPU 0) أول كرت شاشة 
"" = كل النموذج
بطيء جدًا أو يحصل خطأ توزيع CPUلو ما حددته قد يذهب للـ

token=os.environ["HF_TOKEN"]
يتأكيد أنك وافقت عليها Hugging Face محمي برخصة و Gemma لأن نموذج Token نحتاج 
بدون التوكن → النموذج لن يُحمّل
"""
model= AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config= bnb_config,  # ضغط الأوزان
    device_map= {"":0},
    token= os.environ['HF_TOKEN']
)

# -------------------------------------
# اختبار النموذج قبل التدريب
text= "Quote:Imagination is more ,"
device= "cuda:0"

inputs= tokenizer(text, return_tensors="pt").to(device)

outputs= model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens= True))

# ---------------------------------

""" wandb اختصارها Weights & Biases 
..لـ تتبع التدريب الخسارة الدقة
wandb.init() في الكود ما طلبنا تتبع ولا سوينا 
إذا كان موجود wandb تحاول تلقائيًا تشغّل transformers و trl لكن مكتبة

wandb login required المشكلة لو ما عطّلناه غالبا يطلع لك خطأ
أو يطلب تسجيل دخول أو يوقف التدريب فجأة أو يحاول يرسل بيانات للإنترنت مزعج

:الي نعمله
نهائيًا Weights & Biases يا بايثون، قل لكل المكتبات لا تستخدم

:تشبيه بسيط
أنت تتدرّب في البيت و في كاميرا تريد تصوّرك وترفع الفيديو
هذا السطر = 🔌 فصل الكاميرا
هل يؤثّر على التدريب لا 

W&B و تريد تشوف W&B تشيله فقط اذا: عندك حساب
"""
os.environ["WANDB_DISABLED"]= "true"  # تتبع التدريب Weights & Biases تعطيل

# ---------------------------------

# مما يجعل التدريب سريعاً وممكناً على أجهزة عادية "r=8" لتدريب طبقة رقيقة جداً
""" الفكرة
نحن نحدّد الأجزاء التي تتدرّب
باقي النموذج = مجمّد
فقط هذه الأجزاء = تتعلّم

وخاصة داخل Transformer هذه أسماء طبقات حقيقية داخل نموذج 
Self-Attention / Feed Forward Network (MLP)

:Transformer في أي 
Q = Query \ K = Key \ V = Value
يتعلّم على ماذا ينتبه كيف يربط الكلمات (Attention) هذه الثلاثة هي قلب الانتباه 

gate_proj / down_proj
تتحكّم في قوة الإشارة تمرير المعلومات؛ تخصيص أعمق للأسلوب والمعنى
o_proj 
يقرّر كيف نرجّع الناتج لباقي النموذج

ما لازم نحفظ الأسماء لكن تفهم هذي أماكن تعديلها يعطي أكبر تأثير بأقل تكلفة 

ملاحظة المليارين باراميتر موجودات داخل هذي الاسماء وليس العكس
"""
""" كيف أعرف أي أجزاء أغيّر؟
:ثلاث قواعد ذهبية
1. Attention → (q, k, v) \ MLP → (gate, down) الأماكن الأكثر تأثيرًا 
2. حسب نوع المهمة
q_proj, v_proj, o_proj     لو كتابة أسلوب تلخيص حوار ركّز على
gate_proj, down_proj    لو منطق تصنيف أسئلة وأجوبة دقيقة اضف
3. LoRA تدريبها مكلفة تأثيرها قليل في embeddings,layer norms لا تغيّر كل شيء

كل واحد قد يختلف قليلًا LLaMA, Gemma, Mistral
الأسماء من النموذج نفسه و نقدر نطبع الطبقات
for name, module in model.named_modules():
    if "proj" in name:
        print(name)

هل ممكن أختار غلط؟
الاختيار الخاطئ = تأثير ضعيف
وليس كسر النموذج

الأفضل للمبتدئ والمشاريع العملية
["q_proj","o_proj","k_proj","v_proj","gate_proj","down_proj"]
"""
lora_config= LoraConfig(
    """ مثال مبسّط
    q_proj.weight = Matrix (4096 × 4096)
    ماذا يفعل بالضبط "LoRA" هذه المصفوفة لوحدها فيها ملايين أرقام؛
    "r"حجمها يعتمد على ΔW=A × B بل يضيف q_proj.weight (الأصلي) ماذا يفعل بالضبط
    4096 × 8  +  8 × 4096 = ~65 ألف فقط 

    تحدّدها على أساس ثلاث اشياء "r" قيمة 
    مدى التخصيص اللي تريده \ GPU حجم النموذج \ قوة

    القاعدة الذهبية 🔑
    4/8   = 1B – 3B
    8/16  = 7B
    16/32 = 13B+

    غالبا لانها توازن ممتاز بين القوة الذاكرة السرعة تعطي تحسّن واضح r= 8 ليش
    """
    r=8,
    target_modules=["q_proj","o_proj","k_proj","v_proj","gate_proj","down_proj"],
    task_type= "CAUSAL_LM"
)


# ---------------------------------
# (اقتباسات + مؤلفين) "Dataset" تحميل 
from datasets import load_dataset
data= load_dataset("Abirate/english_quotes")

# ---------------------------------
# اشان نتأكد انها شغالة

print(data['train']['author'])

# ---------------------------------
# هذه الدالة تعيد ترتيب البيانات (الاقتباس والقائل)
#  لتكون في قالب نصي واحد يفهمه النموذج أثناء التدريب
def formatting_prompts_func(example):
    output_texts= []

    for quote, author in zip(example['quote'], example['author']):
        text= f"Quote: {quote}\nAuthor: {author}"
        output_texts.append(text)
    return {"text": output_texts}

# تطبيق التنسيق على كل الداتا
data= data.map(formatting_prompts_func, batched=True)
print("Sample format:", data['train'][0]['text'])

# ---------------------------------
print(data['train'])

# ---------------------------------

from trl import SFTTrainer

# تدريب النموذج على الاقتباسات لمدة 100 خطوة
trainer= SFTTrainer(
    model= model,
    train_dataset= data["train"],
    args= transformers.TrainingArguments(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        warmup_steps=2,
        max_steps=100,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=1,
        output_dir="outputs",
        optim= "paged_adamw_8bit"
    ),
    peft_config= lora_config,
)

# ---------------------------------
trainer.train()
# راح يطلب منك مفتاح جيبه من هذا الموقع 
# هذا الموقع يخلينا نشغل SFTtriner 
# https://wandb.ai/ 
# تسجل دخول sign up و جيب المفتاح

# ---------------------------------

text= "Quote:Imagination is more ,"
device= "cuda:0"

inputs= tokenizer(text, return_tensors="pt").to(device)

# مقارنة الأداء قبل وبعد التدريب
outputs= model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens= True))

# "Hugging Face" حفظ النموذج الناتج. لكي ترفعه على 
# trainer.save_model("./my_fine_tuned_gemma")

# ==================================================================












