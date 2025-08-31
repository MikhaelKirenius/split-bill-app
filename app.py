import streamlit as st
from PIL import Image
import pandas as pd
from transformers import AutoModelForVision2Seq,AutoProcessor
import requests
import torch
import xmltodict
from pprint import pprint

MODEL_NAME = 'naver-clova-ix/donut-base-finetuned-cord-v2'

@st.cache_resource
def load_model(model_name:str):
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForVision2Seq.from_pretrained(MODEL_NAME)
    return processor, model

def run_model(processor, model, image_path:str):
    image = Image.open(image_path).convert("RGB")
    decoder_input_ids = processor.tokenizer(
        "<s_cord-v2>", add_special_tokens=False
    ).input_ids
    decoder_input_ids = torch.tensor(decoder_input_ids).unsqueeze(0)
    pixel_values = processor(image, return_tensors="pt").pixel_values

    generation_output = model.generate(
        pixel_values,
        decoder_input_ids=decoder_input_ids,
        max_length=model.decoder.config.max_position_embeddings,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        use_cache=True,
        num_beams=1,
        bad_words_ids=[[processor.tokenizer.unk_token_id]],
        return_dict_in_generate=True,
    )

    decoded_sequence = processor.batch_decode(generation_output.sequences)[0]
    decoded_sequence = decoded_sequence.replace(processor.tokenizer.eos_token, "")
    decoded_sequence = decoded_sequence.replace(processor.tokenizer.pad_token, "")

    # Fix mismatched XML tag
    if "<s_cord-v1>" in decoded_sequence and "</s_cord-v2>" in decoded_sequence:
        decoded_sequence = decoded_sequence.replace("</s_cord-v2>", "</s_cord-v1>")
    elif "<s_cord-v2>" in decoded_sequence and not decoded_sequence.endswith("</s_cord-v2>"):
        decoded_sequence += "</s_cord-v2>"

    bill_dict = xmltodict.parse(decoded_sequence)
    return bill_dict

def extract_to_df(bill_dict):
    menu = bill_dict['s_cord-v2']['s_menu']
    df = pd.DataFrame({
        'Menu Name' : menu['s_nm'],
        "count" : menu['s_cnt'],
        'price' : menu['s_price']
    })
    if "s_cord-v2" in bill_dict and "s_sub_total" in bill_dict["s_cord-v2"]:
        subtotal = bill_dict["s_cord-v2"]["s_sub_total"]["s_subtotal_price"]
        service_price = bill_dict["s_cord-v2"]["s_sub_total"]["s_service_price"]
        tax_price = bill_dict["s_cord-v2"]["s_sub_total"]["s_tax_price"]
    else :
        subtotal = 0
        service_price = 0
        tax_price = 0
    
    return df, subtotal, service_price, tax_price

def split_bill(df, subtotal, service_price, tax_price):
    st.subheader("Pembagian Tagihan")
    num_people = st.number_input("Jumlah Orang", min_value=1, value=2, step=1, key="num_people")
    people_names = []
    menu_choices = {}
    menu_list = df['Menu Name'].tolist()
    menu_prices = df['price'].tolist()
    menu_counts = df['count'].tolist()

    st.write("Masukkan nama dan menu yang dipesan masing-masing orang:")

    for i in range(num_people):
        name = st.text_input(f"Nama Orang ke-{i+1}", key=f"name_{i}")
        people_names.append(name)
        chosen_menu = st.multiselect(
            f"Pilih menu untuk {name if name else f'Orang ke-{i+1}'}",
            options=menu_list,
            key=f"menu_{i}"
        )
        menu_choices[name] = chosen_menu

    assigned_menus = set()
    for name in people_names:
        for menu in menu_choices.get(name, []):
            assigned_menus.add(menu)
    unassigned_menus = set(menu_list) - assigned_menus

    if unassigned_menus:
        st.warning(f"Menu berikut belum dipilih oleh siapapun: {', '.join(unassigned_menus)}")

    if st.button("Hitung Tagihan Per Orang", key="split_bill_btn"):
        if unassigned_menus:
            st.error("Masih ada menu yang belum dipilih oleh siapa pun. Mohon assign semua menu terlebih dahulu.")
            return

        result = {}
        if service_price != 0 and tax_price != 0 and subtotal != 0:
            total_service = float(service_price.replace(",", ""))
            total_tax = float(tax_price.replace(",", ""))
            total_subtotal = float(subtotal.replace(",", ""))   
        else: 
            total_service = 0
            total_tax = 0
            total_subtotal = 0

        menu_price_dict = dict(zip(menu_list, [float(p.replace(",","").replace(".","")) for p in menu_prices]))
        menu_count_dict = dict(zip(menu_list, [int(c) for c in menu_counts]))

        if total_service > 0 and total_tax > 0:
            service_per_person = total_service / num_people if num_people > 0 else 0
            tax_per_person = total_tax / num_people if num_people > 0 else 0
        else:
            service_per_person = 0
            tax_per_person = 0

        shared_costs = {name: 0 for name in people_names if name}

        for menu in menu_list:
            choosers = [name for name in people_names if name in menu_choices and menu in menu_choices[name]]
            if not choosers:
                continue

            count_available = menu_count_dict[menu]
            price = menu_price_dict[menu]

            if len(choosers) <= count_available:
                for person in choosers:
                    shared_costs[person] += price
                    count_available -= 1
            else:
                split_price = (count_available * price) / len(choosers)
                for person in choosers:
                    shared_costs[person] += split_price
                count_available = 0

        for name in people_names:
            if not name:
                continue
            person_total = shared_costs[name]
            person_service = service_per_person
            person_tax = tax_per_person
            person_grand_total = person_total + person_service + person_tax
            result[name] = {
                "Menu": menu_choices[name],
                "Total Menu": person_total,
                "Service": person_service,
                "Tax": person_tax,
                "Total Bayar": person_grand_total
            }

        st.subheader("Total Pembayaran Masing-masing Orang")
        for name, info in result.items():
            st.write(f"**{name}**")
            st.write(f"Menu: {', '.join(info['Menu'])}")
            st.write(f"Total Menu: Rp {info['Total Menu']:,.0f}")
            st.write(f"Service: Rp {info['Service']:,.0f}")
            st.write(f"Tax: Rp {info['Tax']:,.0f}")
            st.write(f"**Total Bayar: Rp {info['Total Bayar']:,.0f}**")

    
def main():
    st.title("Split Bill App")
    st.write("Upload foto struk untuk membagi tagihan secara otomatis.")

    if 'model_loaded' not in st.session_state:
        processor, model = load_model(MODEL_NAME)
        st.session_state['processor'] = processor
        st.session_state['model'] = model
        st.session_state['model_loaded'] = True

    uploaded_file = st.file_uploader("Upload Foto Struk", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Struk yang diupload", use_container_width=True)
        if 'current_file' not in st.session_state or st.session_state['current_file'] != uploaded_file:
            st.session_state['current_file'] = uploaded_file
            with st.spinner("Memproses struk..."):
                bill_dict = run_model(st.session_state['processor'], st.session_state['model'], uploaded_file)
                st.session_state['bill_dict'] = bill_dict

                df, subtotal, service_price, tax_price = extract_to_df(bill_dict)
                st.session_state['df'] = df
                st.session_state['subtotal'] = subtotal
                st.session_state['service_price'] = service_price
                st.session_state['tax_price'] = tax_price

            st.success("Struk berhasil diproses! Silakan lanjutkan ke pembagian tagihan.")

    if 'df' in st.session_state:
        df = st.session_state['df']
        subtotal = st.session_state['subtotal']
        service_price = st.session_state['service_price']
        tax_price = st.session_state['tax_price']

        st.subheader("Detail Menu")
        st.dataframe(df)
        st.write(f"**Subtotal:** Rp {subtotal}")
        st.write(f"**Service Price:** Rp {service_price}")
        st.write(f"**Tax Price:** Rp {tax_price}")
        split_bill(df, subtotal, service_price, tax_price)

if __name__ == "__main__":
    main()

