//go:build unix

package logger_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vmontagh/go-llm-pipeline/pkg/logger"
)

const appName = "photoapp"

func TestDefaultLogFilePath(t *testing.T) {
	home := t.TempDir()
	wantFile := filepath.Join(appName, appName+".log")
	tests := []struct {
		name      string
		home      string
		wantUnder string
	}{
		{name: "user config dir", home: home, wantUnder: home},
		{name: "temp dir without a config dir", wantUnder: filepath.Clean(os.TempDir())},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("HOME", tc.home)
			t.Setenv("XDG_CONFIG_HOME", "")

			got := logger.DefaultLogFilePath(appName)

			if !strings.HasPrefix(got, tc.wantUnder+string(filepath.Separator)) || !strings.HasSuffix(got, wantFile) {
				t.Errorf("DefaultLogFilePath(%q) = %q, want %q under %q", appName, got, wantFile, tc.wantUnder)
			}
		})
	}
}
