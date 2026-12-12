# Removing the inactive F: page file (you apply this; nothing has been changed by Claude)

**Goal:** keep the C: page file as it is now (custom 2,048–4,096 MB, needed for minidumps), remove the F: page
file entry that Windows never attached, and recover its 16,384 MB on F:.

## State before the change (verified 2026-12-12 after restart)
| Item | Value |
|---|---|
| Configured page files | `c:\pagefile.sys 2048 4096`, `f:\pagefile.sys 16384 20480` |
| Active page files | C: only (2,048 MB). F: is **not** attached; it is probably skipped because F: is BitLocker-encrypted. |
| `F:\pagefile.sys` on disk | 16,384 MB (hidden system file) |
| Commit limit | 17.27 GB |
| Free space | C: 7,310 MB · F: 17,767 MB |
| Crash dumps | Small memory dump (minidump), written through the C: page file. **Unaffected by this change.** |

## Change (GUI, needs admin)
1. Press **Win + R**, type `SystemPropertiesPerformance`, press Enter. Then open the **Advanced** tab → **Virtual memory → Change…**
2. Leave "Automatically manage paging file size for all drives" **unticked**.
3. Select **C:**. Check that it shows *Custom size: 2048 – 4096*. **Do not change it.**
4. Select **F:** → choose **No paging file** → click **Set**. Windows may warn about crash dumps or a small page file. That warning is about F: and can be accepted, because C: keeps its page file.
5. Click **OK** on each dialog, then **restart**.

## After the restart: verification (read-only; I can run these for you)
```powershell
# 1. Only C: configured and active
(Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management').PagingFiles
Get-CimInstance Win32_PageFileSetting | Select-Object Name, InitialSize, MaximumSize
Get-CimInstance Win32_PageFileUsage  | Select-Object Name, AllocatedBaseSize
# 2. The F: file is gone and the space is back (expect about 33 GB free on F:)
Test-Path -LiteralPath 'F:\pagefile.sys'
Get-Volume -DriveLetter F | Select-Object @{n='FreeGB';e={[math]::Round($_.SizeRemaining/1GB,2)}}
# 3. Commit limit unchanged (about 17.3 GB) and minidumps still enabled (CrashDumpEnabled = 3)
$os = Get-CimInstance Win32_OperatingSystem; [math]::Round($os.TotalVirtualMemorySize/1MB,2)
(Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\CrashControl').CrashDumpEnabled
```
**Expected result:**
- `PagingFiles` shows only `c:\pagefile.sys 2048 4096`.
- `Test-Path` returns `False`.
- F: has about 33.3 GB free.
- The commit limit is about 17.3 GB.
- `CrashDumpEnabled` is `3`.

**If `F:\pagefile.sys` is still there after the restart:** it is no longer configured or in use, so you can delete it from an **administrator** PowerShell:
`Remove-Item -LiteralPath 'F:\pagefile.sys' -Force`. Re-run the checks afterwards.
