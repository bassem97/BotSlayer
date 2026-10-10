# Waits for tonight's v32 batches (bot.batches) to end, then reads every recording for the value model.
Set-Location C:\Users\basse\Desktop\SyntaxEror\BotSlayer
while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'bot\.batches' }) {
    Start-Sleep 30
}
"batches done at $(Get-Date -Format HH:mm); value read starting" | Out-File out\after_batches.log -Encoding utf8
& .venv\Scripts\python.exe -m recording.value_data *> out\value_data.log
"value read done at $(Get-Date -Format HH:mm)" | Out-File out\after_batches.log -Append -Encoding utf8
