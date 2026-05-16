import glob

for f in glob.glob('*.html'):
    with open(f, 'r', encoding='utf-8') as file:
        content = file.read()
    
    # Try looking for the malformed tag explicitly
    target1 = '<script src=" nav-bell.js\\></script>'
    
    if target1 in content:
        content = content.replace(target1, '<script src="nav-bell.js"></script>')
        with open(f, 'w', encoding='utf-8') as file:
            file.write(content)
            print(f"Fixed {f}")
