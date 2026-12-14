<?php

namespace Tests\Feature;

use App\Jobs\Document\DocumentProcessJob;
use App\Models\ChatSession;
use App\Models\Document;
use App\Models\User;
use Illuminate\Foundation\Testing\RefreshDatabase;
use Illuminate\Http\UploadedFile;
use Illuminate\Support\Facades\Bus;
use Illuminate\Support\Facades\Storage;
use Tests\TestCase;

class DocumentUploadTest extends TestCase
{
    use RefreshDatabase;

    public function test_authenticated_user_can_upload_pdf_and_original_filename_is_saved(): void
    {
        Storage::fake('public');
        Bus::fake();

        $user = User::factory()->create();

        $session = ChatSession::create([
            'user_id' => $user->id,
            'title' => 'Upload test',
        ]);

        $file = UploadedFile::fake()->create(
            'original-document.pdf',
            100,
            'application/pdf'
        );

        $response = $this->actingAs($user, 'sanctum')
            ->postJson("/api/documents/sessions/{$session->id}/users/{$user->id}", [
                'files' => [$file],
            ]);

        $response->assertOk()
            ->assertJson([
                'message' => 'Documents uploaded successfully',
                'processing_started' => true,
            ])
            ->assertJsonPath('documents.0.name', 'original-document.pdf');

        $document = Document::query()->firstOrFail();

        $this->assertSame('original-document.pdf', $document->name);
        $this->assertSame($user->id, $document->user_id);
        $this->assertSame($session->id, $document->chat_session_id);

        Storage::disk('public')->assertExists($document->file_path);

        Bus::assertDispatchedTimes(DocumentProcessJob::class, 1);
    }

    public function test_user_cannot_upload_pdf_to_another_users_session(): void
    {
        Storage::fake('public');
        Bus::fake();

        $owner = User::factory()->create();
        $otherUser = User::factory()->create();

        $session = ChatSession::create([
            'user_id' => $owner->id,
            'title' => 'Private session',
        ]);

        $file = UploadedFile::fake()->create(
            'private-document.pdf',
            100,
            'application/pdf'
        );

        $response = $this->actingAs($otherUser, 'sanctum')
            ->postJson("/api/documents/sessions/{$session->id}/users/{$otherUser->id}", [
                'files' => [$file],
            ]);

        $response->assertForbidden();

        $this->assertDatabaseCount('documents', 0);
        Bus::assertNotDispatched(DocumentProcessJob::class);
    }


    public function test_non_pdf_file_is_rejected(): void
    {
        Storage::fake('public');
        Bus::fake();

        $user = User::factory()->create();

        $session = ChatSession::create([
            'user_id' => $user->id,
            'title' => 'Validation test',
        ]);

        $file = UploadedFile::fake()->create(
            'notes.txt',
            10,
            'text/plain'
        );

        $response = $this->actingAs($user, 'sanctum')
            ->postJson("/api/documents/sessions/{$session->id}/users/{$user->id}", [
                'files' => [$file],
            ]);

        $response->assertUnprocessable()
            ->assertJsonValidationErrors('files.0');

        $this->assertDatabaseCount('documents', 0);
        Bus::assertNotDispatched(DocumentProcessJob::class);
    }


    public function test_file_larger_than_two_megabytes_is_rejected(): void
    {
        Storage::fake('public');
        Bus::fake();

        $user = User::factory()->create();

        $session = ChatSession::create([
            'user_id' => $user->id,
            'title' => 'File size test',
        ]);

        $file = UploadedFile::fake()->create(
            'large-document.pdf',
            2049,
            'application/pdf'
        );

        $response = $this->actingAs($user, 'sanctum')
            ->postJson("/api/documents/sessions/{$session->id}/users/{$user->id}", [
                'files' => [$file],
            ]);

        $response->assertUnprocessable()
            ->assertJsonValidationErrors('files.0');

        $this->assertDatabaseCount('documents', 0);
        Bus::assertNotDispatched(DocumentProcessJob::class);
    }

}
