; Optional NSIS lifecycle hooks for synchronizing the Vocal Fast OBS plugin.
; Never aborts installation or uninstallation if OBS is running or absent.

!macro NSIS_HOOK_POSTINSTALL
  IfFileExists "$INSTDIR\vocal-fast.exe" 0 +2
    nsExec::ExecToLog '"$INSTDIR\vocal-fast.exe" obs install --target auto --no-elevate'
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  IfFileExists "$INSTDIR\vocal-fast.exe" 0 +2
    nsExec::ExecToLog '"$INSTDIR\vocal-fast.exe" obs uninstall --target auto --no-elevate'
!macroend
