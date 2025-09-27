# -*- coding : utf-8 -*-
# coding: utf-8
import re
import pandas as pd
with open(r'E:\AOcean\HTML\SST2004.txt', 'r', encoding='unicode_escape') as f:
    data = f.readlines()
    f.close()
tol = []
for line in data:
    pattern = re.compile(r'(?<=<A HREF=").*?(?=">)')
    string = str(line)
    url = re.findall(pattern, string)
    if (url is not None) and (url != '[]'):
        tol.append(url)
print(tol)
pd.DataFrame(tol).to_txt(r'E:\AOcean\HTML\SST2004shiyan.txt')
