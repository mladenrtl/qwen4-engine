# Records docs/demo.gif: q4e-chat answering one question, in real time.
# Install vhs (brew install vhs), put the path of your first GGUF file on the Env line, stop any running engine,
# then run from the repository root: vhs docs/demo.tape
Output docs/demo.gif

Env M "/path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"

Set Shell bash
Set FontSize 16
Set Width 1100
Set Height 520
Set Padding 16
Set TypingSpeed 40ms
Set Theme "Catppuccin Mocha"

Type `./build/q4e-chat "$M" -n 150 -p "Explain B-trees in three sentences"`
Sleep 500ms
Enter
# q4e-chat ends with its stats line, which has "peak memory" in it
Wait+Screen@180s /peak memory/
Sleep 3s
